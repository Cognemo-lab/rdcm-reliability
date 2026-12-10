"""Cross-validated (nested) ridge regression of continuous outcomes + the whole-pipeline permutation test.

The predictive twin of :mod:`bcx_analyze.core.regression` (D33): that asks, in sample, *which
features are associated* with an outcome; this module asks *how well the whole feature
pattern predicts* the outcome out of sample (design note D35). Generic numpy on an
:class:`~bcx_analyze.core.dataset.AnalysisDataset` (``X``, ``groups``, ``confounds``, the
``half1`` / ``half2`` aux channels) plus an outcome matrix ``Y`` ``[n, m]``; no
connectivity knowledge.

- **Folds** — :func:`grouped_kfold` shuffles the distinct groups (subject ids) with a seeded
  generator and deals them into ``n_splits`` near-equal folds, so a person's rows always
  stay together (D10) and the folds depend on the seed and the groups only, never on ``y``.
  :func:`fold_plan` repeats the outer split ``n_repeats`` times (one seed per repeat, from
  ``numpy.random.SeedSequence(seed)``) and draws each outer training part's inner split
  from the same repeat's generator. :func:`cv_ridge` itself takes one row per person:
  several rows per group (long format) is refused in v1.
- **In-fold steps** (fitted on the training rows of every fit, outer and inner, never on
  the rows they predict): optional covariate removal from ``X``
  (:class:`~bcx_analyze.core.confounds.ConfoundResidualizer`, betas from the training
  slice, never sees ``y``) → standardization (``StandardScaler``) → optional screening →
  ridge. Screening is ``"univariate"`` (top-k by |r| between each standardized feature and
  the training outcome) or ``"reliability"``
  (:class:`~bcx_analyze.core.infold.ReliabilityFilter`, label-blind, on the training
  slice's split halves), with k tuned over ``top_k_grid``. The label-blind part (covariate
  removal, scaling, the reliability filter, the kernels they give) is computed once per
  fit and reused by the observed run and every permutation; the y-dependent part (the
  outcome adjustment, univariate screening, ridge, tuning) is re-run for every column.
- **Outcome adjustment** — ``adjust_outcome=True`` also regresses the covariates out of the
  outcome inside each fit (OLS betas from the training outcome only, applied to the
  held-out outcome); the target, prediction and R² then concern the adjusted outcome.
  ``False`` (default) predicts the outcome as measured from covariate-cleaned features.
- **Ridge in kernel form** — with standardized training features ``Z_tr`` the ridge
  prediction is ``ȳ_tr + K_te (K_tr + λI)⁻¹ (y_tr − ȳ_tr)`` with ``K = Z Z_trᵀ``: the cost
  scales with the number of people, not features, and one eigendecomposition of ``K_tr``
  serves every penalty. The penalty is relative: ``λ = alpha · trace(K_tr) / n_train`` (=
  ``alpha`` × the number of standardized features entering the ridge), so one ``alpha_grid``
  means the same shrinkage for 50 or 76,000 features.
- **Nested CV** — inside each outer training part an inner grouped K-fold chooses
  ``(top_k, alpha)`` by the pooled inner squared error (ties: smaller ``top_k``, then the
  larger ``alpha``); the model is refit on the whole outer training part with that choice
  and predicts the outer held-out people. Every outcome column — and every permuted
  column — tunes on its own.
- **Metrics** per outcome and repeat, pooled over the repeat's outer folds:
  ``R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ_train(fold))²``, where ``ȳ_train(fold)`` is the mean
  training target of the fold that held the person out — so the "predict the training
  mean" baseline scores exactly 0 by construction, and R² < 0 means worse than it;
  Pearson ``r`` and ``mae`` between the out-of-fold prediction and the target.
- **Permutation test** — the statistic is the mean-over-repeats R² per outcome. A
  permutation re-runs the WHOLE nested pipeline on the same fold assignments with permuted
  outcomes, one person permutation ``π`` for every outcome column (keeping their correlation):
  without covariates the outcome rows themselves (``Y[π]``); with covariates the
  Freedman–Lane-style null ``Ŷ + E[π]``, where ``Ŷ`` / ``E`` are the fitted values / residuals
  of each outcome on ``[1, C]`` over all analysed persons (:data:`NULL_SCHEME`). Permuting the
  raw outcome would also break its link with the covariates, which the observed outcome keeps,
  so the observed and permuted statistics would not be exchangeable (a synthetic null
  calibration put the raw-outcome mean p well below its expected value, the
  Freedman–Lane-style null on it; D33 made the same choice in sample). The residuals only
  build the null: the in-fold steps still never see a test row. ``p_perm`` = add-one p over
  the outcome's own null;
  ``p_perm_family`` compares each outcome with the per-permutation MAX over the outcomes
  (≥ ``p_perm``). An outcome whose observed ``r2_mean`` is NaN (no target variance) gets
  NaN for both p values and never sets the family maximum, so the other outcomes' family p
  is what it would be without it. The schedule is
  :func:`~bcx_analyze.core.regression.draw_schedule`'s for ``seed`` (the one the in-sample
  regression draws for the same ``n`` and seed).
- **Interpretation aids (descriptive only)** per outcome × feature, over the outer fits of
  every repeat: ``mean_weight`` — the ridge weight in standardized units (0 in a fit that
  screened the feature out); ``haufe_pattern`` — the covariance, on the training slice, of
  each standardized feature with the model's fitted prediction (Haufe et al. 2014: what the
  prediction reflects in the data, which raw weights of correlated features do not show);
  ``selection_frequency`` — the fraction of outer fits whose chosen screen kept the feature
  (1 without screening).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from bcx_analyze.core.confounds import ConfoundResidualizer, residualize
from bcx_analyze.core.infold import InFoldPipeline, ReliabilityFilter, SklearnStep, slice_context
from bcx_analyze.core.permutation import add_one_p
from bcx_analyze.core.regression import draw_schedule, schedule_fingerprint
from bcx_analyze.core.reliability import ML_CRITERIA

SCREENINGS = (None, "univariate", "reliability")
NULL_SCHEME = {False: "raw outcome rows permuted", True: "freedman_lane: Y_fitted + E[pi] on [1, covariates]"}
DEFAULT_ALPHA_GRID: tuple[float, ...] = tuple(float(a) for a in np.logspace(-3, 3, 13))
DEFAULT_TOP_K_GRID: tuple[int | None, ...] = (100, 1000, 10000, None)

METRIC_COLUMNS: tuple[str, ...] = ("outcome", "repeat", "n", "r2", "r", "mae")
SUMMARY_COLUMNS: tuple[str, ...] = (
    "outcome", "n_repeats", "r2_mean", "r2_sd", "r_mean", "mae_mean", "p_perm", "p_perm_family",
)
FOLD_COLUMNS: tuple[str, ...] = (
    "outcome", "repeat", "fold_id", "n_train", "n_test",
    "chosen_alpha", "chosen_top_k", "n_selected", "penalty", "inner_mse",
)
NULL_COLUMNS: tuple[str, ...] = ("perm", "outcome", "r2_mean")
PREDICTION_COLUMNS: tuple[str, ...] = (
    "row", "outcome", "repeat", "fold_id", "y_target", "y_pred", "y_train_mean",
)

_CHUNK_FLOATS = 2 ** 24     # univariate screening: [p, columns] score matrix per chunk (≈134 MB)
_KERNEL_FLOATS = 2 ** 24    # univariate screening: the [columns, n_fit, n_tr] kernel stacks of every k per chunk
_GATHER_FLOATS = 2 ** 22    # univariate screening: gathered [columns, k, rows] block per sub-chunk


class CVRegressionError(Exception):
    """A cross-validated regression request is malformed or degenerate."""


@dataclass(frozen=True)
class CVRidgeConfig:
    """The model and CV knobs of :func:`cv_ridge` (module docstring)."""

    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID
    screening: str | None = None                    # None | "univariate" | "reliability"
    top_k_grid: tuple[int | None, ...] = DEFAULT_TOP_K_GRID   # used only when screening is set
    reliability_criterion: str = "sem_rel"         # "sem_rel" (default, D8) | "sem"
    adjust_outcome: bool = False
    n_splits: int = 5
    n_repeats: int = 10
    n_splits_inner: int = 5
    seed: int = 0


@dataclass(frozen=True)
class FoldPlan:
    """Every split of a run, as global row indices (they depend on the seed and the groups only)."""

    fold_seeds: tuple[int, ...]                     # one per repeat (SeedSequence(seed))
    outer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...]          # [repeat][fold] → (train, test)
    inner: tuple[tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...], ...]  # [repeat][fold][inner] → (train, val)

    def fold_id(self, repeat: int, fold: int) -> int:
        """The global id of an outer fold (``repeat · n_splits + fold``), also the ``ctx.fold_id`` of its fits."""
        return repeat * len(self.outer[0]) + fold


@dataclass
class CVRidgeResult:
    """One :func:`cv_ridge` run (observed + permutation null)."""

    outcomes: tuple[str, ...]
    metrics: pd.DataFrame               # METRIC_COLUMNS: one row per (outcome, repeat)
    summary: pd.DataFrame               # SUMMARY_COLUMNS: one row per outcome
    folds: pd.DataFrame                 # FOLD_COLUMNS: one row per (outcome, repeat, outer fold)
    null: pd.DataFrame                  # NULL_COLUMNS: one row per (permutation, outcome)
    predictions: pd.DataFrame           # PREDICTION_COLUMNS: one row per (outcome, repeat, row)
    mean_weight: np.ndarray             # [m, p] fold-mean ridge weight, standardized units
    haufe_pattern: np.ndarray           # [m, p] fold-mean training cov(feature, fitted prediction)
    selection_frequency: np.ndarray     # [m, p] fraction of outer fits that kept the feature
    observed: np.ndarray                # [m] mean-over-repeats R² (the statistic)
    r2_null: np.ndarray                 # [n_permutations, m] the statistic per permutation
    p_perm: np.ndarray                  # [m]
    p_perm_family: np.ndarray           # [m]
    plan: FoldPlan
    config: CVRidgeConfig
    n_permutations: int
    schedule_hash: str | None
    null_scheme: str                    # NULL_SCHEME[covariates set]
    top_k_options: tuple[int | None, ...]   # the resolved k options (None = every feature)


# --- folds -----------------------------------------------------------------------------------------

def grouped_kfold(groups, n_splits: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled grouped K-fold → ``[(train_idx, test_idx), ...]`` (positions into ``groups``).

    The distinct groups (sorted, so the row order never matters) are permuted with ``rng`` and
    dealt into ``n_splits`` near-equal folds (``numpy.array_split``); every row of a group
    lands in the same fold, so a person never appears on both sides of a split even when it
    contributes several rows.
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if n_splits < 2:
        raise CVRegressionError(f"n_splits must be >= 2, got {n_splits}")
    if uniq.size < n_splits:
        raise CVRegressionError(f"{uniq.size} groups cannot fill {n_splits} folds")
    chunks = np.array_split(uniq[rng.permutation(uniq.size)], n_splits)
    out = []
    for chunk in chunks:
        test = np.isin(groups, chunk)
        out.append((np.flatnonzero(~test), np.flatnonzero(test)))
    return out


def fold_plan(groups, *, n_splits: int, n_repeats: int, n_splits_inner: int, seed: int) -> FoldPlan:
    """The outer splits of every repeat and the inner splits of every outer training part."""
    if n_repeats < 1:
        raise CVRegressionError(f"n_repeats must be >= 1, got {n_repeats}")
    groups = np.asarray(groups)
    fold_seeds = tuple(int(s) for s in np.random.SeedSequence(seed).generate_state(n_repeats))
    outer, inner = [], []
    for fs in fold_seeds:
        rng = np.random.default_rng(fs)
        splits = grouped_kfold(groups, n_splits, rng)
        ins = []
        for train, _ in splits:
            if np.unique(groups[train]).size < n_splits_inner:
                raise CVRegressionError(f"an outer training part holds {np.unique(groups[train]).size} groups, "
                                        f"fewer than n_splits_inner={n_splits_inner}")
            ins.append(tuple((train[a], train[b]) for a, b in grouped_kfold(groups[train], n_splits_inner, rng)))
        outer.append(tuple(splits))
        inner.append(tuple(ins))
    return FoldPlan(fold_seeds=fold_seeds, outer=tuple(outer), inner=tuple(inner))


# --- metrics ---------------------------------------------------------------------------------------

def r2_oos(y, y_pred, y_train_mean) -> float:
    """Pooled out-of-fold R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ_train)², ȳ_train per row (its fold's training mean).

    ``y_pred == y_train_mean`` gives exactly 0 (the two sums are the same numbers); NaN when
    the denominator is 0.
    """
    y, y_pred, y_train_mean = (np.asarray(a, dtype=float) for a in (y, y_pred, y_train_mean))
    sse = float(np.sum((y - y_pred) ** 2))
    sst = float(np.sum((y - y_train_mean) ** 2))
    return 1.0 - sse / sst if sst > 0 else float("nan")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / den) if den > 0 else float("nan")


# --- the label-blind part of one fit ---------------------------------------------------------------

class _Identity:
    """The final 'estimator' of the label-blind pipeline: it returns the reduced matrix unchanged."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X


@dataclass
class _Fit:
    """One fit (outer or inner): its rows and everything about it that does not depend on ``y``."""

    fold_id: int
    train: np.ndarray
    test: np.ndarray
    ZT: np.ndarray                      # [p, n_train + n_test] standardized features, train rows first
    kernels: list                       # per label-blind k option: (K_all [1, n_fit, n_train], sel or None)

    @property
    def n_tr(self) -> int:
        return self.train.size


def _blind_fit(dataset, train, test, fold_id: int, config: CVRidgeConfig, options) -> _Fit:
    """Fit the label-blind steps on ``train`` (ctx sliced to it), transform train + test, build the kernels."""
    X = dataset.X
    steps = [ConfoundResidualizer()] if dataset.confounds is not None else []
    steps.append(SklearnStep(StandardScaler()))
    pipe = InFoldPipeline(steps, _Identity())
    ctx_tr = slice_context(dataset, train, fold_id)
    ctx_te = slice_context(dataset, test, fold_id)
    pipe.fit(X[train], None, ctx_tr)
    Z = np.vstack([pipe.predict(X[train], ctx_tr), pipe.predict(X[test], ctx_te)])
    ZT = np.ascontiguousarray(Z.T)
    n_tr = train.size
    full = (Z @ Z[:n_tr].T)[None]
    kernels = []
    if config.screening == "reliability":
        for k in options:
            if k is None:
                kernels.append((full, None))
                continue
            filt = ReliabilityFilter(criterion=config.reliability_criterion, top_k=k)
            filt.fit(Z[:n_tr], None, ctx=ctx_tr)
            sel = np.flatnonzero(filt.mask_)
            Zs = Z[:, sel]
            kernels.append(((Zs @ Zs[:n_tr].T)[None], sel))
    else:
        kernels.append((full, None))       # no screening, or univariate's "every feature" option
    return _Fit(fold_id=fold_id, train=train, test=test, ZT=ZT, kernels=kernels)


# --- the y-dependent part ------------------------------------------------------------------------

def _targets(Ycols: np.ndarray, fit: _Fit, C: np.ndarray | None, adjust: bool) -> tuple[np.ndarray, np.ndarray]:
    """``(T_tr, T_te)``: the outcome columns on the fit's rows, adjusted in-fold when ``adjust``.

    The adjustment is :func:`~bcx_analyze.core.confounds.residualize` with ``fit_on`` = the
    training rows: OLS betas of each outcome column on ``[1, C]`` from the training rows only,
    applied to the held-out rows.
    """
    rows = np.concatenate([fit.train, fit.test])
    T = Ycols[rows]
    if adjust:
        T = residualize(T, C[rows], fit_on=np.arange(fit.n_tr))
    return T[:fit.n_tr], T[fit.n_tr:]


def _univariate_kernels(fit: _Fit, T_tr: np.ndarray, ks: list[int]) -> list:
    """Per column: rank features by |Z_trᵀ (t − t̄)| (∝ |r|), keep the top k, kernel per k in ``ks``.

    Returns ``[(K_all [b, n_fit, n_tr], sel [b, k]) for k in ks]``.
    """
    n_tr, n_fit = fit.n_tr, fit.ZT.shape[1]
    Tc = T_tr - T_tr.mean(axis=0)
    scores = np.abs(Tc.T @ fit.ZT[:, :n_tr].T)                     # [b, p]
    kmax = max(ks)
    # one partition at every k: idx[:, :k] is then exactly the top k of each column, for every k
    idx = np.argpartition(-scores, [k - 1 for k in ks], axis=1)[:, :kmax]   # [b, kmax]
    b = idx.shape[0]
    out = [np.empty((b, n_fit, n_tr)) for _ in ks]
    step = max(1, _GATHER_FLOATS // (kmax * n_fit))
    for c0 in range(0, b, step):
        G = fit.ZT[idx[c0:c0 + step]]                              # [bs, kmax, n_fit]
        K = np.zeros((G.shape[0], n_fit, n_tr))
        lo = 0
        for i, k in enumerate(ks):
            blk = G[:, lo:k, :]
            K += np.swapaxes(blk, 1, 2) @ blk[:, :, :n_tr]
            out[i][c0:c0 + step] = K
            lo = k
    return [(out[i], idx[:, :k]) for i, k in enumerate(ks)]


def _kernels(fit: _Fit, T_tr: np.ndarray, config: CVRidgeConfig, options) -> list:
    """The kernel per k option for these columns (label-blind kernels are shared by every column)."""
    if config.screening != "univariate":
        return fit.kernels
    finite = [k for k in options if k is not None]
    per_k = dict(zip(finite, _univariate_kernels(fit, T_tr, finite))) if finite else {}
    return [fit.kernels[0] if k is None else per_k[k] for k in options]


def _ridge_grid(K_all: np.ndarray, n_tr: int, T_tr: np.ndarray, alphas: np.ndarray):
    """Kernel-ridge predictions of the held-out rows for every alpha → ``(pred [L, b, n_te], ybar [b], lam [L, c])``.

    ``K_all`` is ``[c, n_fit, n_tr]`` with ``c`` = 1 (one kernel shared by every column) or
    ``b`` (one per column); ``T_tr`` is ``[n_tr, b]``. One eigendecomposition per kernel serves
    every penalty: ``ŷ = ȳ + K_te U diag(1 / (s + λ)) Uᵀ (t − ȳ)``.
    """
    ybar = T_tr.mean(axis=0)
    Tc = T_tr - ybar
    K_tr, K_te = K_all[:, :n_tr, :], K_all[:, n_tr:, :]
    s, U = np.linalg.eigh(K_tr)
    s = np.clip(s, 0.0, None)
    scale = np.trace(K_tr, axis1=1, axis2=2) / n_tr                # [c] mean diagonal
    if not (scale > 0).all():
        raise CVRegressionError("a training kernel is zero: every feature entering the ridge is constant "
                                "on a training slice")
    lam = alphas[:, None] * scale[None, :]                          # [L, c]
    UtT = (np.swapaxes(U, 1, 2) @ Tc.T[:, :, None])[..., 0]         # [b, n_tr]
    coef = UtT[None] / (s[None] + lam[:, :, None])                  # [L, b, n_tr]
    pred = ((K_te @ U)[None] @ coef[..., None])[..., 0]             # [L, b, n_te]
    return pred + ybar[None, :, None], ybar, lam


# --- the driver ------------------------------------------------------------------------------------

def cv_ridge(
    dataset,
    Y,
    *,
    config: CVRidgeConfig = CVRidgeConfig(),
    n_permutations: int = 1000,
    outcomes=None,
) -> CVRidgeResult:
    """Nested, repeated, grouped CV of kernel ridge for every column of ``Y`` + the permutation test.

    ``dataset`` supplies ``X``, ``groups`` (one row per group), ``confounds`` (removed from
    ``X`` in-fold when not None; also the outcome adjustment's design) and, for
    ``screening="reliability"``, the ``half1`` / ``half2`` aux channels; ``dataset.y`` is not
    read. ``Y`` is ``[n, m]`` (a 1-D vector is one outcome); ``outcomes`` names its columns.
    ``n_permutations = 0`` runs the observed analysis only (p values NaN). Module docstring
    for the method.
    """
    X = np.asarray(dataset.X, dtype=float)
    n, p = X.shape
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[0] != n or Y.shape[1] < 1:
        raise CVRegressionError(f"Y must be [n_samples={n}, n_outcomes >= 1], got shape {Y.shape}")
    if not np.isfinite(Y).all():
        raise CVRegressionError("Y holds non-finite values; drop those rows first")
    m = Y.shape[1]
    outcomes = tuple(f"y{j}" for j in range(m)) if outcomes is None else tuple(str(o) for o in outcomes)
    if len(outcomes) != m:
        raise CVRegressionError(f"{len(outcomes)} outcome names for {m} columns")
    groups = np.asarray(dataset.groups)
    if np.unique(groups).size != n:
        raise CVRegressionError(
            "several rows share a group (long format: a person contributes several rows); cross-validated "
            "regression takes one row per person in v1 — derive one row per person (e.g. a difference score)")
    _check_config(config, dataset)
    if int(n_permutations) < 0:
        raise CVRegressionError(f"n_permutations must be >= 0, got {n_permutations}")
    n_permutations = int(n_permutations)
    options = _top_k_options(config, p)
    alphas = np.asarray(config.alpha_grid, dtype=float)
    a_order = np.argsort(-alphas, kind="stable")                    # ties prefer the larger alpha
    C = None if dataset.confounds is None else np.asarray(dataset.confounds, dtype=float)

    plan = fold_plan(groups, n_splits=config.n_splits, n_repeats=config.n_repeats,
                     n_splits_inner=config.n_splits_inner, seed=config.seed)
    schedule = draw_schedule(n, n_permutations, config.seed) if n_permutations else np.empty((0, n), dtype=np.intp)
    Ycols = np.concatenate([Y] + _permuted_outcomes(Y, C, schedule), axis=1)   # [n, (1 + n_perm) · m]
    n_cols = Ycols.shape[1]
    chunk = n_cols if config.screening != "univariate" else _univariate_chunk(m, n, p, options)

    R = config.n_repeats
    sse = np.zeros((R, n_cols))
    sst = np.zeros((R, n_cols))
    weight_sum = np.zeros((m, p))
    haufe_sum = np.zeros((m, p))
    sel_count = np.zeros((m, p))
    fold_rows: list[dict] = []
    pred_rows: list[pd.DataFrame] = []
    n_outer = 0

    for r in range(R):
        for f, (train, test) in enumerate(plan.outer[r]):
            fid = plan.fold_id(r, f)
            outer = _blind_fit(dataset, train, test, fid, config, options)
            inners = [_blind_fit(dataset, itr, iva, fid, config, options) for itr, iva in plan.inner[r][f]]
            n_outer += 1
            for c0 in range(0, n_cols, chunk):
                cols = Ycols[:, c0:c0 + chunk]
                b = cols.shape[1]
                inner_sse = np.zeros((len(options), alphas.size, b))
                n_val = 0
                for fit in inners:
                    T_tr, T_te = _targets(cols, fit, C, config.adjust_outcome)
                    for i, (K_all, _) in enumerate(_kernels(fit, T_tr, config, options)):
                        pred, _, _ = _ridge_grid(K_all, fit.n_tr, T_tr, alphas)
                        inner_sse[i] += np.sum((T_te.T[None] - pred) ** 2, axis=2)
                    n_val += fit.test.size
                grid = inner_sse[:, a_order, :].reshape(-1, b)          # k ascending, alpha descending
                best = np.argmin(grid, axis=0)
                k_best, a_best = best // alphas.size, a_order[best % alphas.size]
                T_tr, T_te = _targets(cols, outer, C, config.adjust_outcome)
                kernels = _kernels(outer, T_tr, config, options)
                y_pred = np.empty((test.size, b))
                for i, (K_all, _) in enumerate(kernels):
                    hit = np.flatnonzero(k_best == i)
                    if hit.size:
                        pred, _, _ = _ridge_grid(K_all, outer.n_tr, T_tr, alphas)
                        y_pred[:, hit] = pred[a_best[hit], hit, :].T
                ybar = T_tr.mean(axis=0)
                sse[r, c0:c0 + b] += np.sum((T_te - y_pred) ** 2, axis=0)
                sst[r, c0:c0 + b] += np.sum((T_te - ybar) ** 2, axis=0)
                if c0 == 0:                                              # the observed columns 0..m-1
                    for j in range(m):
                        i, a = int(k_best[j]), int(a_best[j])
                        K_all, sel = kernels[i]
                        Kj = K_all[0] if K_all.shape[0] == 1 else K_all[j]
                        sj = sel if sel is None or sel.ndim == 1 else sel[j]
                        w, h, lam = _interpret(outer, Kj, sj, T_tr[:, j], alphas[a])
                        if sj is None:
                            weight_sum[j] += w
                            sel_count[j] += 1
                        else:
                            weight_sum[j, sj] += w
                            sel_count[j, sj] += 1
                        haufe_sum[j] += h
                        fold_rows.append({
                            "outcome": outcomes[j], "repeat": r, "fold_id": fid,
                            "n_train": int(train.size), "n_test": int(test.size),
                            "chosen_alpha": float(alphas[a]),
                            "chosen_top_k": float("nan") if options[i] is None else float(options[i]),
                            "n_selected": int(p if sj is None else sj.size), "penalty": lam,
                            "inner_mse": float(grid[best[j], j] / n_val),
                        })
                        pred_rows.append(pd.DataFrame({
                            "row": test, "outcome": outcomes[j], "repeat": r, "fold_id": fid,
                            "y_target": T_te[:, j], "y_pred": y_pred[:, j], "y_train_mean": float(ybar[j]),
                        }))

    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(sst > 0, 1.0 - sse / sst, np.nan)              # [R, n_cols]
    stat = r2.mean(axis=0).reshape(1 + n_permutations, m)
    observed, r2_null = stat[0], stat[1:]
    if n_permutations:
        p_perm = add_one_p(np.sum(r2_null >= observed[None], axis=0), n_permutations)
        # A NaN r2_mean (zero target variance, e.g. a constant outcome) never sets a
        # permutation's family maximum; an all-NaN row is -inf and reaches nothing.
        fam = np.where(np.isnan(r2_null), -np.inf, r2_null).max(axis=1)
        p_family = add_one_p(np.sum(fam[:, None] >= observed[None], axis=0), n_permutations)
        nan_obs = np.isnan(observed)               # a NaN statistic has no p, never the minimum
        p_perm[nan_obs] = np.nan
        p_family[nan_obs] = np.nan
    else:
        p_perm = p_family = np.full(m, np.nan)

    predictions = pd.concat(pred_rows, ignore_index=True)[list(PREDICTION_COLUMNS)]
    metrics = _metrics(predictions, outcomes, R)
    summary = _summary(metrics, outcomes, observed, p_perm, p_family, R)
    null = pd.DataFrame({"perm": np.repeat(np.arange(n_permutations), m),
                         "outcome": np.tile(np.array(outcomes, dtype=object), n_permutations),
                         "r2_mean": r2_null.ravel()})[list(NULL_COLUMNS)]
    return CVRidgeResult(
        outcomes=outcomes, metrics=metrics, summary=summary,
        folds=pd.DataFrame(fold_rows, columns=list(FOLD_COLUMNS)),
        null=null, predictions=predictions,
        mean_weight=weight_sum / n_outer, haufe_pattern=haufe_sum / n_outer,
        selection_frequency=sel_count / n_outer,
        observed=observed, r2_null=r2_null, p_perm=np.asarray(p_perm, dtype=float),
        p_perm_family=np.asarray(p_family, dtype=float), plan=plan, config=config,
        n_permutations=n_permutations,
        schedule_hash=schedule_fingerprint(schedule) if n_permutations else None,
        null_scheme=NULL_SCHEME[C is not None],
        top_k_options=tuple(options),
    )


def _permuted_outcomes(Y: np.ndarray, C: np.ndarray | None, schedule: np.ndarray) -> list[np.ndarray]:
    """One ``[n, m]`` outcome matrix per schedule row (module docstring, **Permutation test**).

    No covariates → ``Y[π]``. Covariates → ``Ŷ + E[π]`` with ``E`` =
    :func:`~bcx_analyze.core.confounds.residualize` of every outcome column on ``[1, C]``
    (all rows) and ``Ŷ = Y − E``: the covariate-explained part stays with its person, the rest
    is permuted.
    """
    if C is None or len(schedule) == 0:
        return [Y[pi] for pi in schedule]
    E = residualize(Y, C)
    fitted = Y - E
    return [fitted + E[pi] for pi in schedule]


def _interpret(fit: _Fit, K_all: np.ndarray, sel, t_tr: np.ndarray, alpha: float):
    """One observed outer fit at its chosen setting → ``(weights on sel, haufe [p], λ)``.

    Dual coefficients ``a = (K_tr + λI)⁻¹ (t − t̄)``; weights ``Z_tr[:, sel]ᵀ a`` (standardized
    units); the fitted prediction minus its mean is ``K_tr a`` (the training columns of ``Z``
    are centred), so the Haufe pattern is ``Z_trᵀ K_tr a / (n_tr − 1)`` over every feature.
    """
    n_tr = fit.n_tr
    K_tr = K_all[:n_tr]
    lam = float(alpha * np.trace(K_tr) / n_tr)
    a = np.linalg.solve(K_tr + lam * np.eye(n_tr), t_tr - t_tr.mean())
    Ztr = fit.ZT[:, :n_tr]
    w = (Ztr if sel is None else Ztr[sel]) @ a
    h = Ztr @ (K_tr @ a) / (n_tr - 1)
    return w, h, lam


def _metrics(predictions: pd.DataFrame, outcomes, n_repeats: int) -> pd.DataFrame:
    rows = []
    for o in outcomes:
        for r in range(n_repeats):
            d = predictions[(predictions["outcome"] == o) & (predictions["repeat"] == r)]
            y, yh, yb = (d[c].to_numpy(dtype=float) for c in ("y_target", "y_pred", "y_train_mean"))
            rows.append({"outcome": o, "repeat": r, "n": int(len(d)), "r2": r2_oos(y, yh, yb),
                         "r": _pearson(y, yh), "mae": float(np.mean(np.abs(y - yh)))})
    return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))


def _summary(metrics, outcomes, observed, p_perm, p_family, n_repeats: int) -> pd.DataFrame:
    rows = []
    for j, o in enumerate(outcomes):
        d = metrics[metrics["outcome"] == o]
        rows.append({"outcome": o, "n_repeats": n_repeats, "r2_mean": float(observed[j]),
                     "r2_sd": float(d["r2"].std(ddof=1)) if n_repeats > 1 else float("nan"),
                     "r_mean": float(d["r"].mean()), "mae_mean": float(d["mae"].mean()),
                     "p_perm": float(p_perm[j]), "p_perm_family": float(p_family[j])})
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def _top_k_options(config: CVRidgeConfig, p: int) -> list[int | None]:
    """The k options in tie-break order: finite ``k < p`` ascending, then None (= every feature).

    No screening → ``[None]``. A ``k >= p`` is the same as every feature; duplicates drop.
    """
    if config.screening is None:
        return [None]
    finite = sorted({int(k) for k in config.top_k_grid if k is not None and int(k) < p})
    every = any(k is None or int(k) >= p for k in config.top_k_grid)
    return finite + ([None] if every else [])


def _univariate_chunk(m: int, n: int, p: int, options) -> int:
    """Columns per chunk under univariate screening (R131): bound the score matrix AND the kernel stacks.

    A chunk of ``b`` columns holds the ``[b, p]`` score matrix and, per fit,
    :func:`_univariate_kernels`' ``[b, n_fit, n_tr]`` stack for every finite k option
    (``n_fit`` and ``n_tr`` are at most ``n``). With few features the score bound alone
    let ``b`` reach every permutation column, so memory grew with ``b · n² · len(ks)``.
    Never fewer than ``m`` (the observed columns share the first chunk). Every column is
    computed independently, so the chunk size changes memory use only, not a value.
    """
    n_k = max(1, sum(k is not None for k in options))
    return max(m, min(_CHUNK_FLOATS // max(p, 1), _KERNEL_FLOATS // max(n_k * n * n, 1)))


def _check_config(config: CVRidgeConfig, dataset) -> None:
    if config.screening not in SCREENINGS:
        raise CVRegressionError(f"screening must be one of {SCREENINGS}, got {config.screening!r}")
    alphas = np.asarray(config.alpha_grid, dtype=float)
    if alphas.ndim != 1 or alphas.size == 0 or not (np.isfinite(alphas) & (alphas > 0)).all():
        raise CVRegressionError(f"alpha_grid must hold positive finite numbers, got {config.alpha_grid}")
    if alphas.size != np.unique(alphas).size:
        raise CVRegressionError(f"alpha_grid repeats a value: {config.alpha_grid}")
    if config.screening is not None:
        ks = list(config.top_k_grid)
        if not ks or any(k is not None and (isinstance(k, bool) or int(k) < 1) for k in ks):
            raise CVRegressionError(f"top_k_grid must hold integers >= 1 or None, got {config.top_k_grid}")
    if config.screening == "reliability" and config.reliability_criterion not in ML_CRITERIA:
        raise CVRegressionError(
            f"reliability_criterion must be one of {ML_CRITERIA} (the filter keeps the lowest values, an "
            f"error's; R127), got {config.reliability_criterion!r}")
    if config.screening == "reliability" and not {"half1", "half2"} <= set(dataset.aux):
        raise CVRegressionError("screening='reliability' needs the half1 / half2 aux channels (split halves)")
    if config.adjust_outcome and dataset.confounds is None:
        raise CVRegressionError("adjust_outcome=True needs covariates (dataset.confounds) to adjust for")
    if config.n_splits_inner < 2:
        raise CVRegressionError(f"n_splits_inner must be >= 2, got {config.n_splits_inner}")
