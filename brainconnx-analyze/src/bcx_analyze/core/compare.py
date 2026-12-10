"""Comparing two per-feature result tables — effect agreement, set overlap, reliability.

Generic (no connectivity knowledge): every function takes plain 1-D arrays that
the caller has already **aligned** (row ``k`` of side ``a`` and row ``k`` of side
``b`` describe the same feature). The connectivity adapter
(:mod:`bcx_analyze.connectivity.compare_run`) does the EC ↔ FC alignment and
feeds these; nothing here recomputes a statistic — the inputs are persisted
interface-③ columns (``t``, ``cohens_d``, ``reliability_icc_c``, …).

Three questions:

- **Effect agreement** (:func:`effect_agreement`) — do the two sides rank and
  sign the features the same way? Pearson r, Spearman ρ, sign agreement.
  *Read against a null baseline:* two maps estimated from the same subjects'
  same data agree even with no group effect (shared subject-level noise moves
  both), so an r is only informative above what a genuine-null dataset shows.
- **Set overlap** (:func:`set_overlap`) — do the significant sets coincide more
  than chance? Counts, Jaccard ``|A∩B| / |A∪B|``, the overlap expected under
  independence ``n_a·n_b/N``, the one-sided hypergeometric p
  ``P(X ≥ n_both)`` (= one-sided Fisher exact) and the 2×2 odds ratio. The p
  assumes exchangeable features; correlated features make it anti-conservative,
  so it is descriptive.
- **Reliability contrast** (:func:`reliability_contrast`) — D25: an observed
  effect shrinks by about ``sqrt(reliability)``. Per side: median ICC, median
  ``sqrt(ICC)`` ceiling, median ``|d|`` and median per-feature disattenuated
  ``|d| / sqrt(max(ICC, floor))``; across sides the observed median-``|d|``
  ratio ``a/b`` and the ratio reliability alone predicts,
  ``sqrt(median ICC_a / median ICC_b)``. If the two ratios match, the gap in
  observed effects is what the reliability gap predicts. *That prediction holds
  for effects standardised by the between-subject SD* (an unpaired Cohen's d, a
  correlation): measurement error inflates that SD by ``1 / sqrt(ICC)``. A paired
  mass-univariate d (mean difference / SD of the differences) is standardised by
  the within-subject change instead, whose noise the ICC does not govern, so for
  a paired run the observed ratio is descriptive and need not match the
  predicted one (review row R136).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

# ICC floor for per-feature disattenuation: |d| / sqrt(max(icc, ICC_FLOOR)). A
# near-zero (or negative) ICC would otherwise blow the corrected effect up; at
# 0.10 the largest inflation is sqrt(10) ≈ 3.2×.
ICC_FLOOR = 0.10


class CompareError(ValueError):
    """Empty, misaligned or otherwise unusable comparison input."""


@dataclass(frozen=True)
class Agreement:
    """Agreement of two aligned per-feature effects (finite pairs only)."""

    n: int                       # pairs with both values finite
    pearson_r: float
    spearman_rho: float
    sign_agreement: float        # fraction of pairs (both non-zero) with the same sign
    n_signed: int                # pairs entering sign_agreement

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Overlap:
    """Overlap of two boolean masks over one common universe."""

    n_universe: int
    n_a: int
    n_b: int
    n_both: int
    jaccard: float               # |A∩B| / |A∪B|; NaN when both sets are empty
    expected_both: float         # n_a · n_b / N — the overlap under independence
    odds_ratio: float            # 2×2 sample odds ratio (scipy fisher_exact); may be inf / NaN
    p_hypergeom: float           # P(X ≥ n_both), X ~ Hypergeom(N, n_a, n_b) — one-sided enrichment

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ReliabilitySide:
    """One side's reliability summary (features with a finite ICC)."""

    n: int
    median_icc: float
    median_ceiling: float                    # median sqrt(max(icc, 0))
    median_abs_d: float                      # NaN when no effect size was given
    median_disattenuated_abs_d: float        # median |d| / sqrt(max(icc, floor))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ReliabilityContrast:
    """Side ``a`` against side ``b``: does reliability explain the effect gap?"""

    a: ReliabilitySide
    b: ReliabilitySide
    observed_ratio: float        # median|d|_a / median|d|_b (NaN without effect sizes)
    predicted_ratio: float       # sqrt(median icc_a / median icc_b) — the reliability-only prediction
    disattenuated_ratio: float   # median disattenuated |d|_a / _b
    icc_floor: float

    def to_dict(self) -> dict:
        return {"a": self.a.to_dict(), "b": self.b.to_dict(),
                "observed_ratio": self.observed_ratio, "predicted_ratio": self.predicted_ratio,
                "disattenuated_ratio": self.disattenuated_ratio, "icc_floor": self.icc_floor}


# --- effect agreement -----------------------------------------------------------

def effect_agreement(a, b) -> Agreement:
    """Pearson r, Spearman ρ and sign agreement of two aligned 1-D arrays.

    Pairs with a non-finite value on either side are dropped (``n`` reports how
    many remain). Fewer than 3 pairs, or a constant side, gives NaN correlations
    rather than a scipy warning. Sign agreement counts only pairs where both
    values are non-zero.
    """
    a, b = _aligned(a, b, "effect_agreement")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = int(a.size)
    if n >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0:
        r = float(stats.pearsonr(a, b)[0])
        rho = float(stats.spearmanr(a, b)[0])
    else:
        r = rho = float("nan")
    signed = (a != 0) & (b != 0)
    n_signed = int(signed.sum())
    sign = float(np.mean(np.sign(a[signed]) == np.sign(b[signed]))) if n_signed else float("nan")
    return Agreement(n=n, pearson_r=r, spearman_rho=rho, sign_agreement=sign, n_signed=n_signed)


# --- set overlap ----------------------------------------------------------------

def set_overlap(mask_a, mask_b) -> Overlap:
    """Overlap of two boolean significance masks over the same universe of features."""
    a = np.asarray(mask_a)
    b = np.asarray(mask_b)
    if a.dtype != bool or b.dtype != bool:
        raise CompareError(f"set_overlap: masks must be boolean, got {a.dtype} / {b.dtype}")
    a, b = _aligned(a, b, "set_overlap")
    N = int(a.size)
    n_a, n_b = int(a.sum()), int(b.sum())
    n_both = int((a & b).sum())
    union = int((a | b).sum())
    jaccard = n_both / union if union else float("nan")
    expected = n_a * n_b / N
    table = [[n_both, n_a - n_both], [n_b - n_both, N - n_a - n_b + n_both]]
    odds = float(stats.fisher_exact(table)[0])
    p = float(stats.hypergeom.sf(n_both - 1, N, n_a, n_b)) if n_a and n_b else 1.0
    return Overlap(n_universe=N, n_a=n_a, n_b=n_b, n_both=n_both, jaccard=jaccard,
                   expected_both=expected, odds_ratio=odds, p_hypergeom=min(p, 1.0))


# --- reliability contrast (D25) ------------------------------------------------------

def reliability_side(icc, d=None, *, floor: float = ICC_FLOOR) -> ReliabilitySide:
    """One side's medians over features with a finite ICC (and finite ``d`` when given)."""
    icc = _vector(icc, "reliability_side: icc")
    if d is None:
        ok = np.isfinite(icc)
        absd = None
    else:
        absd = np.abs(_vector(d, "reliability_side: d"))
        if absd.size != icc.size:
            raise CompareError(f"reliability_side: d has {absd.size} values, icc {icc.size}")
        ok = np.isfinite(icc) & np.isfinite(absd)
    if not ok.any():
        raise CompareError("reliability_side: no feature has a finite reliability"
                           + ("" if d is None else " and a finite effect"))
    icc = icc[ok]
    nan = float("nan")
    med_d = float(np.median(absd[ok])) if absd is not None else nan
    dis = float(np.median(absd[ok] / np.sqrt(np.maximum(icc, floor)))) if absd is not None else nan
    return ReliabilitySide(n=int(ok.sum()), median_icc=float(np.median(icc)),
                           median_ceiling=float(np.median(np.sqrt(np.maximum(icc, 0.0)))),
                           median_abs_d=med_d, median_disattenuated_abs_d=dis)


def reliability_contrast(icc_a, icc_b, d_a=None, d_b=None, *,
                         floor: float = ICC_FLOOR) -> ReliabilityContrast:
    """D25 contrast of two sides (the sides need not have the same features).

    ``predicted_ratio`` = ``sqrt(median icc_a / median icc_b)`` — NaN when either
    median ICC is ≤ 0 (no ceiling to compare). Pass both ``d`` arrays or neither.
    """
    if (d_a is None) != (d_b is None):
        raise CompareError("reliability_contrast: pass effect sizes for both sides or neither")
    if not 0 < floor <= 1:
        raise CompareError(f"reliability_contrast: floor must be in (0, 1], got {floor}")
    a = reliability_side(icc_a, d_a, floor=floor)
    b = reliability_side(icc_b, d_b, floor=floor)
    predicted = (float(np.sqrt(a.median_icc / b.median_icc))
                 if a.median_icc > 0 and b.median_icc > 0 else float("nan"))
    return ReliabilityContrast(a=a, b=b, observed_ratio=_ratio(a.median_abs_d, b.median_abs_d),
                               predicted_ratio=predicted,
                               disattenuated_ratio=_ratio(a.median_disattenuated_abs_d,
                                                          b.median_disattenuated_abs_d),
                               icc_floor=float(floor))


# --- helpers ------------------------------------------------------------------------

def _vector(x, what: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise CompareError(f"{what}: expected a 1-D array, got shape {arr.shape}")
    if arr.size == 0:
        raise CompareError(f"{what}: empty input")
    return arr


def _aligned(a, b, what: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 1 or b.ndim != 1:
        raise CompareError(f"{what}: expected 1-D arrays, got shapes {a.shape} / {b.shape}")
    if a.size == 0 or b.size == 0:
        raise CompareError(f"{what}: empty input")
    if a.size != b.size:
        raise CompareError(f"{what}: misaligned input ({a.size} vs {b.size} values); "
                           "align the two tables on the feature id first")
    if a.dtype != bool:
        a = a.astype(float)
    if b.dtype != bool:
        b = b.astype(float)
    return a, b


def _ratio(x: float, y: float) -> float:
    return float(x / y) if np.isfinite(x) and np.isfinite(y) and y > 0 else float("nan")


__all__ = [
    "ICC_FLOOR",
    "Agreement",
    "CompareError",
    "Overlap",
    "ReliabilityContrast",
    "ReliabilitySide",
    "effect_agreement",
    "reliability_contrast",
    "reliability_side",
    "set_overlap",
]
