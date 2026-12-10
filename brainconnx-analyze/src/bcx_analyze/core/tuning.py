"""Hyperparameter tuning for the classification core (D27) — sweep + nested CV.

The classification driver (:mod:`bcx_analyze.core.cvperm`) runs one fixed pipeline
per fold. This module answers "which pipeline?" for a grid of ``(top_k, C)``
settings — the reliability filter's feature budget and the linear model's inverse
regularisation — in two deliberately different ways:

- :func:`sweep_cv` — the **outer sweep**: one ordinary :func:`~bcx_analyze.core.cvperm.run_cv`
  per grid point, tabulated. It is a *diagnostic curve*: because every point is
  scored on the same test folds, picking its best row and calling that "the
  accuracy" is optimistic (the choice was made by looking at test folds). The
  artifact labels it as a sweep, not a result.
- :func:`nested_cv` — the **honest** number. For each outer fold, an *inner* CV
  over the outer **train** rows only picks the grid point, a fresh pipeline is
  refit with that setting on the whole outer train slice, and the outer test fold
  is scored. The pooled outer out-of-fold metrics are the accuracy of the *tuned
  procedure*; per-fold choices are kept so instability is visible.

The leakage boundary is :func:`~bcx_analyze.core.dataset.subset_dataset`: the
inner loop receives a dataset built from the outer train rows alone — ``X``,
``y``, ``groups``, ``confounds`` and every ``aux`` channel (the split halves the
reliability filter reads) — so nothing an inner fold sees can come from an outer
test row. The inner splitter is :class:`~sklearn.model_selection.GroupKFold` in
both designs (a paired design would otherwise derive leave-one-subject-out inside
every outer fold, which is prohibitively slow); it still keeps a subject's rows
together.

Everything here is generic: the caller supplies ``build_for(params)``, a function
returning a zero-arg pipeline builder for one grid point (the adapter's
parameterised twin of ``classify_run._pipeline_builder``). No ROI, block or
bundle knowledge enters this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from bcx_analyze.core.cv import make_splitter
from bcx_analyze.core.cvperm import run_cv
from bcx_analyze.core.dataset import subset_dataset
from bcx_analyze.core.infold import slice_context
from bcx_analyze.core.metrics import classification_metrics

SWEEP_COLUMNS: tuple[str, ...] = (
    "top_k", "C", "n_selected_mean",
    "acc", "sensitivity", "specificity", "bac", "auc",
    "bac_fold_mean", "bac_fold_sd", "n_folds",
)
NESTED_FOLD_COLUMNS: tuple[str, ...] = (
    "fold_id", "n_train", "n_test",
    "chosen_top_k", "chosen_C", "inner_bac", "n_selected",
    "acc", "sensitivity", "specificity", "bac", "auc",
)
_METRICS = ("acc", "sensitivity", "specificity", "bac", "auc")


class TuningError(Exception):
    """A tuning grid or nested-CV request is malformed."""


@dataclass
class NestedCVResult:
    """One nested cross-validation (D27)."""

    fold_table: pd.DataFrame     # one row per OUTER fold, columns = NESTED_FOLD_COLUMNS
    pooled: dict                 # pooled outer out-of-fold metrics (the honest number)
    choices: dict                # {"top_k": {value: count}, "C": {value: count}}
    design: str
    n_splits_inner: int
    select_by: str


# --- grid --------------------------------------------------------------------

def make_grid(top_k_grid, C_grid, n_features: int) -> list[dict]:
    """The ``(top_k, C)`` cross product in grid order, clipped to ``n_features``.

    Order is ``top_k`` ascending (outer), then ``C`` ascending (inner). A
    ``top_k`` of ``None`` means "all features" and becomes ``n_features``; every
    ``top_k`` is clipped to ``n_features``. After clipping, duplicate
    ``(top_k, C)`` points are dropped keeping the **first** — so with P = 56 a grid
    of ``(25, 50, 100, 250, 500, ...)`` collapses to ``(25, 50, 56)``. Each dict
    carries ``top_k`` (effective), ``C`` and ``top_k_requested`` (the unclipped
    value, ``None`` for "all") for the manifest echo.
    """
    if n_features < 1:
        raise TuningError(f"n_features must be >= 1, got {n_features}")
    top_k_grid = list(top_k_grid)
    C_grid = list(C_grid)
    if not top_k_grid or not C_grid:
        raise TuningError("top_k_grid and C_grid must both be non-empty")
    for k in top_k_grid:
        if k is not None and (isinstance(k, bool) or int(k) != k or k < 1):
            raise TuningError(f"top_k values must be positive integers or None, got {k!r}")
    for C in C_grid:
        if not np.isfinite(C) or C <= 0:
            raise TuningError(f"C values must be finite and > 0, got {C!r}")

    def _eff(k):
        return n_features if k is None else min(int(k), n_features)

    # ascending by the effective top_k; a stable sort keeps the requested order
    # among values that clip to the same point, so "keep the first" is well defined.
    top_ks = sorted(top_k_grid, key=_eff)
    Cs = sorted(float(C) for C in C_grid)

    grid: list[dict] = []
    seen: set[tuple[int, float]] = set()
    for k in top_ks:
        for C in Cs:
            key = (_eff(k), C)
            if key in seen:
                continue
            seen.add(key)
            grid.append({"top_k": key[0], "C": key[1], "top_k_requested": k})
    return grid


# --- outer sweep ---------------------------------------------------------------

def sweep_cv(dataset, build_for, grid, *, n_splits: int = 5) -> pd.DataFrame:
    """One :func:`run_cv` per grid point; one row per grid point (``SWEEP_COLUMNS``).

    ``build_for(params) -> zero-arg pipeline builder``. The CV itself is the
    unchanged core driver (design-derived splitter, in-fold refits), so each row
    is exactly what a fixed-setting classification run would report — which is
    also why the table as a whole is *optimistic* if read as a maximum.
    """
    rows = []
    for params in grid:
        res = run_cv(dataset, build_for(params), n_splits=n_splits)
        ft = res.fold_table
        rows.append({
            "top_k": int(params["top_k"]),
            "C": float(params["C"]),
            "n_selected_mean": float(ft["n_selected"].mean()),
            **{m: float(res.pooled[m]) for m in _METRICS},
            "bac_fold_mean": float(ft["bac"].mean()),
            "bac_fold_sd": float(ft["bac"].std(ddof=1)) if len(ft) > 1 else float("nan"),
            "n_folds": int(len(ft)),
        })
    return pd.DataFrame(rows, columns=list(SWEEP_COLUMNS))


# --- nested CV -----------------------------------------------------------------

def nested_cv(
    dataset,
    build_for,
    grid,
    *,
    n_splits_outer: int = 5,
    n_splits_inner: int = 5,
    select_by: str = "bac",
) -> NestedCVResult:
    """Nested cross-validation over ``grid`` (D27) — the honest tuned accuracy.

    Outer splitter: :func:`~bcx_analyze.core.cv.make_splitter` (paired →
    leave-one-subject-out, as the plain classification run). Per outer fold:

    1. ``inner = subset_dataset(dataset, train_idx)`` — outer train rows only.
    2. For every grid point, ``run_cv(inner, build_for(params),
       splitter=GroupKFold(n_splits_inner))``; the point with the highest inner
       pooled ``select_by`` wins. **Ties go to the earlier grid point** (smaller
       ``top_k``, then smaller ``C``): the comparison is strict ``>`` in grid
       order, and a NaN score never wins.
    3. Refit ``build_for(best)()`` on the whole outer train slice, with a
       :class:`~bcx_analyze.core.infold.FoldContext` sliced from the full dataset
       exactly as :func:`run_cv` does, and score the outer test rows.

    Returns the per-outer-fold table (``NESTED_FOLD_COLUMNS``, with the chosen
    setting and its inner BAC), the pooled outer out-of-fold metrics, and
    ``choices`` — value counts of ``chosen_top_k`` and ``chosen_C`` over folds.
    No permutation test is run here.
    """
    if select_by not in _METRICS:
        raise TuningError(f"select_by must be one of {_METRICS}, got {select_by!r}")
    grid = list(grid)
    if not grid:
        raise TuningError("grid is empty")

    X, y, groups = dataset.X, dataset.y, dataset.groups
    p = X.shape[1]
    outer, design = make_splitter(groups, y, n_splits=n_splits_outer)

    fold_rows: list[dict] = []
    oof_true, oof_pred, oof_score = [], [], []

    for fold_id, (train_idx, test_idx) in enumerate(outer.split(X, y, groups)):
        inner = subset_dataset(dataset, train_idx)
        n_inner_groups = np.unique(inner.groups).size
        if n_inner_groups < n_splits_inner:
            raise TuningError(
                f"outer fold {fold_id}: {n_inner_groups} train subjects < "
                f"n_splits_inner={n_splits_inner}; lower n_splits_inner"
            )

        best_i, best_score, best_bac = 0, -np.inf, np.nan
        for i, params in enumerate(grid):
            inner_res = run_cv(
                inner, build_for(params),
                n_splits=n_splits_inner, splitter=GroupKFold(n_splits=n_splits_inner),
            )
            score = float(inner_res.pooled[select_by])
            if np.isnan(score):
                score = -np.inf                     # a NaN score never wins
            # grid point 0 seeds the choice; afterwards the comparison is STRICT,
            # so an exact tie keeps the earlier (smaller top_k, then smaller C) point.
            if i == 0 or score > best_score:
                best_i, best_score, best_bac = i, score, float(inner_res.pooled["bac"])
        best = grid[best_i]

        # Refit with the chosen setting on the whole outer train slice; the
        # contexts are sliced from the FULL dataset exactly as run_cv does.
        ctx_train = slice_context(dataset, train_idx, fold_id)
        ctx_test = slice_context(dataset, test_idx, fold_id)
        pipe = build_for(best)()
        pipe.fit(X[train_idx], y[train_idx], ctx_train)
        y_pred = pipe.predict(X[test_idx], ctx_test)
        score_test = pipe.decision_scores(X[test_idx], ctx_test)
        n_selected = int(pipe.selected_indices(p).size)

        metrics = classification_metrics(y[test_idx], y_pred, score_test)
        fold_rows.append({
            "fold_id": fold_id,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "chosen_top_k": int(best["top_k"]),
            "chosen_C": float(best["C"]),
            "inner_bac": best_bac,
            "n_selected": n_selected,
            **metrics,
        })
        oof_true.extend(y[test_idx].tolist())
        oof_pred.extend(np.asarray(y_pred).tolist())
        oof_score.extend(np.asarray(score_test, dtype=float).tolist())

    if not fold_rows:
        raise TuningError("nested CV produced no outer folds; check n_splits_outer vs group count")

    fold_table = pd.DataFrame(fold_rows, columns=list(NESTED_FOLD_COLUMNS))
    pooled = classification_metrics(
        np.asarray(oof_true), np.asarray(oof_pred), np.asarray(oof_score, dtype=float)
    )
    choices = {
        "top_k": _value_counts(fold_table["chosen_top_k"]),
        "C": _value_counts(fold_table["chosen_C"]),
    }
    return NestedCVResult(
        fold_table=fold_table,
        pooled=pooled,
        choices=choices,
        design=design,
        n_splits_inner=n_splits_inner,
        select_by=select_by,
    )


def _value_counts(s: pd.Series) -> dict:
    """``{value: count}`` in ascending value order, with native Python keys/values."""
    vc = s.value_counts().sort_index()
    return {k.item() if hasattr(k, "item") else k: int(v) for k, v in vc.items()}
