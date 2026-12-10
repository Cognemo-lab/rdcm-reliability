"""Mass-univariate two-group testing — one test per feature (interface ③ core).

Generic: operates only on an :class:`~bcx_analyze.core.dataset.AnalysisDataset`
(``X``/``y``/``groups``), knows nothing about connectivity. Runs D10's *single
path* — the design is **detected**, not configured:

- **paired** — every subject (``groups``) appears exactly once in each class of
  ``y``. The natural design for two within-subject conditions; tested with a
  related/paired t-test (:func:`scipy.stats.ttest_rel`) on each subject's
  ``cond1 − cond0`` difference. This is the primary target.
- **unpaired** — otherwise (disjoint subject sets). Tested with Welch's
  unequal-variance t-test (:func:`scipy.stats.ttest_ind`, ``equal_var=False``).
  Must run without crashing; secondary.

Everything is vectorised across features. The returned table is indexed by
``dataset.feature_ids`` and carries per-feature effect, CI, effect size, and
both uncorrected and Benjamini–Hochberg-FDR p-values. Permutation p-values
(:mod:`bcx_analyze.core.permutation`) and reliability
(:mod:`bcx_analyze.core.reliability`) are merged onto this table by the runner.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TEST_BY_DESIGN = {"paired": "paired_t", "unpaired": "welch_t"}


class MassUnivariateError(Exception):
    """The dataset cannot support a two-group mass-univariate test."""


# --- design detection & extraction (shared with the permutation engine) -----

def detect_design(groups: np.ndarray, y: np.ndarray) -> str:
    """Return ``"paired"`` or ``"unpaired"`` from the (groups, y) structure (D10).

    Paired iff there are exactly two classes and every group contributes exactly
    one sample to each. The unpaired (disjoint-subjects) case then falls out as
    the degenerate case — no switch to misconfigure.
    """
    classes = np.unique(y)
    if classes.size != 2:
        raise MassUnivariateError(
            f"two-group test needs exactly 2 classes in y, got {classes.size}"
        )
    c0, c1 = classes
    for g in np.unique(groups):
        yg = y[groups == g]
        if not (np.sum(yg == c0) == 1 and np.sum(yg == c1) == 1):
            return "unpaired"
    return "paired"


def paired_class_arrays(
    X: np.ndarray, groups: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list]:
    """Per-subject class stacks: ``(A0, A1, subject_order)``.

    ``A0``/``A1`` are ``[n_subjects, n_features]`` — each subject's class-0 and
    class-1 sample — with subjects ordered by first appearance in ``groups`` so
    the result is deterministic. Assumes a paired design (see
    :func:`detect_design`).
    """
    c0, c1 = np.unique(y)
    order: list = []
    seen: set = set()
    for g in groups:
        if g not in seen:
            seen.add(g)
            order.append(g)
    idx0, idx1 = {}, {}
    for i, (g, yy) in enumerate(zip(groups, y)):
        (idx0 if yy == c0 else idx1)[g] = i
    A0 = X[[idx0[g] for g in order]]
    A1 = X[[idx1[g] for g in order]]
    return A0, A1, order


def paired_difference_matrix(
    X: np.ndarray, groups: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, list]:
    """``cond1 − cond0`` per subject: ``([n_subjects, n_features], subject_order)``."""
    A0, A1, order = paired_class_arrays(X, groups, y)
    return A1 - A0, order


def _split_by_class(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c0, c1 = np.unique(y)
    return X[y == c0], X[y == c1]


# --- Benjamini–Hochberg FDR (hand-rolled; no statsmodels) --------------------

def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg FDR-adjusted p-values.

    Sort ascending, scale each by ``n / rank``, then take the cumulative minimum
    from the largest p downward to enforce monotonicity, and clip to 1. The
    result is ``>= p`` elementwise and monotone in ``p``. A NaN input (e.g. a
    zero-variance feature) is not a test: it stays NaN and is not counted in
    ``n``, so the other features' adjusted p are those of the block without it.
    """
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = q.size
    if n == 0:
        return out
    order = np.argsort(q, kind="mergesort")
    ranks = np.arange(1, n + 1)
    scaled = q[order] * n / ranks
    adj_desc = np.minimum.accumulate(scaled[::-1])[::-1]
    adj = np.empty(n, dtype=float)
    adj[order] = np.clip(adj_desc, 0.0, 1.0)
    out[ok] = adj
    return out


# --- the per-feature test ----------------------------------------------------

def mass_univariate(dataset, *, ci: float = 0.95) -> pd.DataFrame:
    """Per-feature two-group test over ``dataset``; table indexed by feature_ids.

    Columns: ``n_used, mean_diff, mean_diff_ci_low, mean_diff_ci_high, t, df,
    cohens_d, p_unc, p_fdr``. ``mean_diff`` is ``cond1 − cond0`` (class 1 minus
    class 0). ``p_fdr`` is the Benjamini–Hochberg adjusted p; thresholding it
    against an alpha is a report-time concern (the runner echoes ``fdr_alpha``
    into the manifest from settings).
    """
    X, y, groups = dataset.X, dataset.y, dataset.groups
    if y is None:
        raise MassUnivariateError("mass-univariate testing requires a labelled y")
    _require_finite(X)

    design = detect_design(groups, y)
    if design == "paired":
        stats_dict = _paired_stats(X, groups, y, ci)
    else:
        stats_dict = _welch_stats(X, y, ci)

    require_some_finite_t(stats_dict["t"])
    stats_dict["p_fdr"] = benjamini_hochberg(stats_dict["p_unc"])

    cols = [
        "n_used", "mean_diff", "mean_diff_ci_low", "mean_diff_ci_high",
        "t", "df", "cohens_d", "p_unc", "p_fdr",
    ]
    return pd.DataFrame(
        {c: stats_dict[c] for c in cols},
        index=pd.Index(dataset.feature_ids, name="feature_id"),
    )


def _paired_stats(X, groups, y, ci) -> dict:
    A0, A1, _ = paired_class_arrays(X, groups, y)
    D = A1 - A0                                            # [n_subj, n_feat]
    n = D.shape[0]
    if n < 2:
        raise MassUnivariateError(f"paired test needs >= 2 subjects, got {n}")
    t, p = stats.ttest_rel(A1, A0, axis=0)

    mean_diff = D.mean(axis=0)
    sd = D.std(axis=0, ddof=1)
    df = n - 1
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.5 + ci / 2, df)
    with np.errstate(divide="ignore", invalid="ignore"):
        cohens_d = mean_diff / sd
    return {
        "n_used": np.full(D.shape[1], n, dtype=int),
        "mean_diff": mean_diff,
        "mean_diff_ci_low": mean_diff - tcrit * se,
        "mean_diff_ci_high": mean_diff + tcrit * se,
        "t": np.asarray(t, dtype=float),
        "df": np.full(D.shape[1], float(df)),
        "cohens_d": cohens_d,
        "p_unc": np.asarray(p, dtype=float),
    }


def _welch_stats(X, y, ci) -> dict:
    X0, X1 = _split_by_class(X, y)
    n0, n1 = X0.shape[0], X1.shape[0]
    if n0 < 2 or n1 < 2:
        raise MassUnivariateError(
            f"Welch test needs >= 2 samples per class, got n0={n0}, n1={n1}"
        )
    t, p = stats.ttest_ind(X1, X0, axis=0, equal_var=False)

    m0, m1 = X0.mean(0), X1.mean(0)
    v0, v1 = X0.var(0, ddof=1), X1.var(0, ddof=1)
    mean_diff = m1 - m0
    se = np.sqrt(v0 / n0 + v1 / n1)
    df = welch_df(v0, n0, v1, n1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tcrit = stats.t.ppf(0.5 + ci / 2, df)
        sp = np.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2))
        cohens_d = mean_diff / sp
    return {
        "n_used": np.full(X.shape[1], n0 + n1, dtype=int),
        "mean_diff": mean_diff,
        "mean_diff_ci_low": mean_diff - tcrit * se,
        "mean_diff_ci_high": mean_diff + tcrit * se,
        "t": np.asarray(t, dtype=float),
        "df": np.asarray(df, dtype=float),
        "cohens_d": cohens_d,
        "p_unc": np.asarray(p, dtype=float),
    }


def welch_df(v0, n0: int, v1, n1: int) -> np.ndarray:
    """Welch–Satterthwaite degrees of freedom, vectorised over features.

    ``v0``/``v1`` are the per-feature sample variances (``ddof=1``) of the two
    classes with ``n0``/``n1`` samples. The one place the formula lives — shared
    with :mod:`bcx_analyze.core.permutation` (NBS threshold resolution).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return (v0 / n0 + v1 / n1) ** 2 / (
            (v0 / n0) ** 2 / (n0 - 1) + (v1 / n1) ** 2 / (n1 - 1)
        )


def require_some_finite_t(t: np.ndarray) -> None:
    """Fail loudly when no feature has a finite, non-zero t.

    A lone NaN t (one zero-variance feature) is legitimate and passes through
    as NaN. A t-map that is degenerate *everywhere* is not: it means the two
    classes are identical across the board — most likely the same data loaded
    twice (a byte-identical pair of folders once produced an all-NaN map that
    downstream read as "0 significant"). What "degenerate" looks like depends
    on the design: paired identical conditions give an all-NaN map (0/0 on
    every zero difference); unpaired identical groups give t == 0 exactly, or
    a NaN/0 mix when SciPy's variance hits catastrophic cancellation. Both are
    caught here. Shared with :mod:`bcx_analyze.core.permutation`.
    """
    t = np.asarray(t, dtype=float)
    finite = np.isfinite(t)
    if t.size and not (finite & (t != 0)).any():
        raise MassUnivariateError(
            f"every one of the {t.size} features has a non-finite or exactly-zero "
            "t — the two groups appear identical (paired: zero within-pair "
            "difference; unpaired: zero between-group difference); check that "
            "the two inputs are genuinely different data."
        )


def _require_finite(X: np.ndarray) -> None:
    if not np.isfinite(X).all():
        raise MassUnivariateError(
            "X contains non-finite values; the core expects finite features "
            "(the connectivity adapter's inclusion filtering guarantees this). "
            "Reliability halves may be NaN — those are handled separately."
        )
