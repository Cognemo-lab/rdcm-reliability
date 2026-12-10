"""In-fold pipeline — leakage-safe feature reduction threaded with a FoldContext.

The analysis seam, §2.2–§2.4 (``docs/design_notes.md``). The classification driver slices every side channel
(``confounds``, each ``aux`` channel) to the fold *before* handing it to a step,
so a step never sees a global index and cannot leak by construction. During
``fit`` the sliced side data is the **train** slice; during ``transform`` it is
whatever slice matches the ``X`` passed in (the test slice at predict time). That
is the whole point of :func:`slice_context`.

- :class:`FoldContext` — the pre-sliced side data for one fold (§2.2).
- :class:`InFoldStep` — the ``fit``/``transform`` protocol every step implements.
- :class:`InFoldPipeline` — an ordered list of steps + a final stock sklearn
  estimator; threads ``ctx`` through every step and reduces ``X`` down the chain.
- :class:`SklearnStep` — wraps any stock sklearn transformer (e.g. ``StandardScaler``)
  and simply ignores ``ctx``.
- :class:`ReliabilityFilter` — the emblematic in-fold, label-blind selector (§2.4):
  it selects features on split-half reliability computed on the **train** slice of
  the ``half1`` / ``half2`` aux channels alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from bcx_analyze.core.reliability import ML_CRITERIA, reliability_per_feature


class InFoldError(Exception):
    """An in-fold step or pipeline is misconfigured or degenerate."""


@dataclass
class FoldContext:
    """Side data for one fold, **pre-sliced** to match the ``X`` being passed (§2.2).

    ``confounds`` and every ``aux`` channel are already restricted to the fold's
    rows, so a step operates only on local data and can never index the global
    sample set. ``is_permutation`` lets a step behave differently under the
    permutation null if it ever needs to (steps here do not).
    """

    fold_id: int
    confounds: np.ndarray | None = None
    aux: dict[str, np.ndarray] = field(default_factory=dict)
    is_permutation: bool = False


@runtime_checkable
class InFoldStep(Protocol):
    """A fold-aware transformer (§2.2). ``ctx`` carries the pre-sliced side data."""

    def fit(self, X: np.ndarray, y: np.ndarray | None, *, ctx: FoldContext) -> "InFoldStep": ...

    def transform(self, X: np.ndarray, *, ctx: FoldContext) -> np.ndarray: ...


def slice_context(
    dataset,
    idx: np.ndarray,
    fold_id: int,
    is_permutation: bool = False,
) -> FoldContext:
    """Build a :class:`FoldContext` with confounds and every aux channel sliced to ``idx``.

    The driver calls this once per (fold, split) so steps receive side data already
    aligned to the ``X`` they are handed — the leakage-safety guarantee of §2.2.
    """
    confounds = None if dataset.confounds is None else dataset.confounds[idx]
    aux = {k: v[idx] for k, v in dataset.aux.items()}
    return FoldContext(
        fold_id=fold_id, confounds=confounds, aux=aux, is_permutation=is_permutation
    )


class SklearnStep:
    """Adapt a stock sklearn transformer to the :class:`InFoldStep` protocol.

    Fits and transforms on ``X`` alone; ``ctx`` (confounds, aux) is ignored. Use it
    to drop any label-free transformer — e.g. ``StandardScaler`` — into an
    :class:`InFoldPipeline`.
    """

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None, *, ctx: FoldContext) -> "SklearnStep":
        self.transformer.fit(X)
        return self

    def transform(self, X, *, ctx: FoldContext) -> np.ndarray:
        return self.transformer.transform(X)


class ReliabilityFilter:
    """In-fold, label-blind feature selection on split-half reliability (D8, §2.4).

    ``fit`` computes :func:`reliability_per_feature` on the **train** slice of the
    ``half1`` / ``half2`` aux channels only — never on labels, never on the test
    rows — and stores a boolean ``mask_`` over the input features. ``transform``
    keeps ``X[:, mask_]``.

    Selection assumes an *error-like* criterion where **lower is more reliable**:
    ``criterion="sem_rel"`` (the ML default per D8 as amended 2026-12-07: SEM / the
    feature's mean magnitude, scale-free) or ``"sem"`` (raw units, the default before
    0.1.0; :mod:`bcx_analyze.core.reliability`).
    ``threshold`` keeps features with a value ``<= threshold``; ``top_k`` keeps the
    ``k`` lowest. Any other criterion (``"icc_c"``, a higher-is-better ratio) is
    refused, since keeping its lowest values keeps the least reliable features
    (R120). Features whose value is NaN (too few usable split-half subjects; for
    ``"sem_rel"`` also a zero mean magnitude) are never kept. Exactly one of
    ``threshold`` / ``top_k`` must be given.
    """

    def __init__(self, criterion: str = "sem_rel", threshold: float | None = None, top_k: int | None = None):
        if criterion not in ML_CRITERIA:
            raise InFoldError(
                f"ReliabilityFilter keeps the lowest values, so its criterion must be an error, one of "
                f"{ML_CRITERIA}; got {criterion!r} (an ICC is higher-is-better: the filter would keep "
                "the least reliable features)"
            )
        if (threshold is None) == (top_k is None):
            raise InFoldError(
                "ReliabilityFilter needs exactly one of threshold or top_k "
                f"(got threshold={threshold!r}, top_k={top_k!r})"
            )
        if top_k is not None and top_k < 1:
            raise InFoldError(f"top_k must be >= 1, got {top_k!r}")
        self.criterion = criterion
        self.threshold = threshold
        self.top_k = top_k

    def fit(self, X, y=None, *, ctx: FoldContext) -> "ReliabilityFilter":
        if "half1" not in ctx.aux or "half2" not in ctx.aux:
            raise InFoldError(
                "ReliabilityFilter needs the 'half1'/'half2' aux channels; the "
                "connectivity adapter supplies them when split-half is available"
            )
        rel = reliability_per_feature(ctx.aux["half1"], ctx.aux["half2"], self.criterion)
        mask = self._select(rel)
        if not mask.any():
            raise InFoldError(
                "ReliabilityFilter selected no features "
                f"(criterion={self.criterion!r}, threshold={self.threshold!r}, "
                f"top_k={self.top_k!r}); loosen the filter"
            )
        self.reliability_ = rel
        self.mask_ = mask
        self.n_selected_ = int(mask.sum())
        return self

    def _select(self, rel: np.ndarray) -> np.ndarray:
        finite = np.isfinite(rel)
        if self.threshold is not None:
            return finite & (rel <= self.threshold)
        # top_k: the k lowest values; NaN pushed to +inf so it is never kept.
        keyed = np.where(finite, rel, np.inf)
        order = np.argsort(keyed, kind="mergesort")
        k_eff = min(self.top_k, int(finite.sum()))
        mask = np.zeros(rel.shape, dtype=bool)
        mask[order[:k_eff]] = True
        return mask

    def transform(self, X, *, ctx: FoldContext) -> np.ndarray:
        return X[:, self.mask_]


class InFoldPipeline:
    """An ordered list of :class:`InFoldStep` + a final stock sklearn estimator.

    ``fit`` threads ``ctx`` through each step (fitting then transforming, so the
    next step sees the reduced ``X``) and fits the estimator on the fully reduced
    matrix. ``predict`` / :meth:`decision_scores` re-apply the fitted steps to a new
    ``X`` under that fold's ``ctx`` and call through to the estimator.
    """

    def __init__(self, steps, estimator):
        self.steps = list(steps)
        self.estimator = estimator

    def fit(self, X, y, ctx: FoldContext) -> "InFoldPipeline":
        Xt = X
        for step in self.steps:
            step.fit(Xt, y, ctx=ctx)
            Xt = step.transform(Xt, ctx=ctx)
        self.estimator.fit(Xt, y)
        return self

    def _reduce(self, X, ctx: FoldContext) -> np.ndarray:
        Xt = X
        for step in self.steps:
            Xt = step.transform(Xt, ctx=ctx)
        return Xt

    def predict(self, X, ctx: FoldContext) -> np.ndarray:
        return self.estimator.predict(self._reduce(X, ctx))

    def decision_scores(self, X, ctx: FoldContext) -> np.ndarray:
        """Positive-class score: ``predict_proba[:, 1]`` if available, else ``decision_function``."""
        Xt = self._reduce(X, ctx)
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(Xt)[:, 1]
        return self.estimator.decision_function(Xt)

    def selected_indices(self, n_features: int) -> np.ndarray:
        """Original-feature indices surviving every reducing step, in final order.

        Composes each step's ``mask_`` (a boolean over that step's *input* space)
        back to the original ``n_features`` axis, so a downstream reader can map the
        estimator's per-feature coefficients onto the input matrix. Steps without a
        ``mask_`` (e.g. a scaler) pass all indices through, so with no filter this
        returns ``arange(n_features)``.
        """
        idx = np.arange(n_features)
        for step in self.steps:
            mask = getattr(step, "mask_", None)
            if mask is not None:
                idx = idx[mask]
        return idx
