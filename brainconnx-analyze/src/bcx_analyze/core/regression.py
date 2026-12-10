"""Continuous regression with Freedman–Lane permutation — the in-sample core (interface ③ core).

Generic (no connectivity knowledge): per feature ``j`` of ``X`` [n, P], the OLS
**full model**

    X_j = b0 + b · x + Z · g + e        (x = the outcome column, Z = k confounds)

and its coefficient ``b`` on ``x`` with ``t``, ``df = n − 2 − k``, the partial
correlation ``partial_r = t / sqrt(t² + df)`` (= corr(M_Z x, M_Z X_j), sign = sign
of t), the parametric two-sided p, and permutation p values. The full model is
always fitted: residualising ``X`` on ``Z`` and then testing the RAW ``x`` (the
2-group runners' pre-test shortcut) gives the *semipartial* association when
``x`` correlates with ``Z`` — ``b`` shrunk toward zero and the wrong df.

**Linear algebra.** ``Q0`` = an orthonormal basis of ``[1, Z]`` (``numpy.linalg.qr``).
``M_Z v = v − Q0 (Q0ᵀ v)`` removes what the confounds (and the intercept) explain.
With ``x_r = M_Z x`` and ``q_x = x_r / ‖x_r‖``, ``W = [Q0, q_x]`` is an orthonormal
basis of the whole design ``[1, x, Z]``, and for ANY data column ``y`` (Frisch–
Waugh–Lovell):

    b = q_xᵀ y / ‖x_r‖,   SSE = ‖y‖² − ‖Wᵀ y‖²,   t = q_xᵀ y / sqrt(SSE / df).

**Freedman–Lane** (the runner's only scheme; Freedman & Lane 1983; Winkler et al.
2014, as in FSL randomise / PALM): fit the reduced model ``X ~ [1, Z]`` → fitted
``F`` and residuals ``R = M_Z X``; per permutation ``π`` shuffle the ROWS of ``R``
with ONE row order shared by every feature, form ``X* = F + R[π]`` and refit the
full model. The t of ``x`` does not change when anything in span[1, Z] is added to
the data, so ``t(X*) = t(R[π])``; and ``‖R[π]‖² = ‖R‖²`` per column (a row shuffle
keeps the sum of squares), so a permutation only needs ``Wᵀ R[π]`` — a
``(k + 2) × P`` product, computed as ``W[π⁻¹]ᵀ R`` so ``R`` is never copied.
:func:`permuted_t_maps` streams those t maps in chunks (bounded memory); a test
checks them against a naive refit on the same schedule.

**Validation-only schemes** (``scheme=``; never used by the runner): ``"manly"``
shuffles the rows of the raw (centred) ``X`` against the whole design, and
``"draper_stoneman"`` shuffles the outcome ``x`` alone with ``Z`` fixed — the
naive "shuffle the outcome" idea. Under exactly normal errors and no strong
confound all three are close to exact; they part ways with skewed / heavy-tailed
errors, a confound correlated with the outcome, and high-leverage points, where
Freedman–Lane is the robust default (Winkler et al. 2014). They exist so the
synthetic smoke can show the difference.

**p values** (add-one, as :mod:`bcx_analyze.core.permutation`): per feature
``p_perm = (1 + #{|t*| ≥ |t|}) / (n_perm + 1)``; FWER ``p_perm_fwer`` from the
per-permutation max |t| over the block's features (``≥ p_perm`` always); BH-FDR
on ``p_unc`` (``p_fdr``) and on ``p_perm`` (``p_perm_fdr``) within the block.
``subsets=`` adds per-permutation maxima over named feature subsets, and
:func:`family_correction` combines several feature sets that used the SAME
schedule into one family (BH on their ``p_perm`` + max-T over the union).

**Degenerate features.** A feature with nothing left after the confounds (a
constant column, or one inside span[1, Z]) gets NaN statistics and is ignored by
the maxima — one NaN, never a crash; if every feature is degenerate it is an
error. Non-finite ``X``, ``x`` or ``Z`` are errors (drop incomplete rows first).

**Exchangeability.** One row per subject, plain row shuffles. ``groups`` (the
subject id per row), when given, must be unique — paired / repeated-subject data
are out of scope in v1.

**Specification curves.** :func:`specification_curve` fits
many specifications ``y ~ 1 + x + Z`` on the same rows and ONE schedule —
specifications with byte-identical ``x`` and ``Z`` in one :func:`permuted_t_maps`
call, so each permutes its own reduced-model residuals with the shared row order —
and :func:`joint_test` combines a subset of them: the count of specifications
significant in the dominant direction (p = 1 when none is), the median partial r
(two-sided) and max-T within the subset, each against its permutation null. Every
p value of the module uses the one tie rule (``_TIE_RTOL``, via ``_reach``) and the
package's one add-one formula (:func:`~bcx_analyze.core.permutation.add_one_p`). Not
a results-format artifact: a caller that uses it writes its own folder.

**Influence.** :func:`influence` gives OLS diagnostics of one column in the same
full model: Cook's D over all parameters, DFBETAS of ``x``, and the fit without the
max-D row — summaries only, never which row (the reading rule "a large |r| at
icc ≈ 0 may be leverage").
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from bcx_analyze.core.massuniv import benjamini_hochberg
from bcx_analyze.core.permutation import add_one_p

SCHEMES = ("freedman_lane", "manly", "draper_stoneman")
RUNNER_SCHEME = "freedman_lane"

# The transient [chunk·(k+2), P] product is kept under this many floats
# (~128 MB); chunking never changes values, only memory.
_CHUNK_ELEMENTS = 2 ** 24
_PERM_CHUNK = 2000
# Ties: a permuted |t| within this relative distance of the observed |t| counts
# as reaching it (the identity permutation must count; floating noise between
# the observed fit and the permutation path is ~1e-15).
_TIE_RTOL = 1e-10
# A feature is degenerate when its reduced-model residual sum of squares is at
# floating-point noise relative to its own scale.
_DEGENERATE_SCALE = 1e4 * np.finfo(float).eps


class RegressionError(ValueError):
    """The data cannot support the continuous regression (bad shapes, rank, NaN …)."""


@dataclass
class OlsFit:
    """Observed full-model statistics per feature (``P`` = number of features)."""

    b: np.ndarray               # [P] coefficient of x (data units per outcome unit)
    se: np.ndarray              # [P] its standard error
    t: np.ndarray               # [P]
    partial_r: np.ndarray       # [P] t / sqrt(t² + df)
    p_unc: np.ndarray           # [P] parametric two-sided p
    df: int                     # n − 2 − k
    n: int
    n_confounds: int
    degenerate: np.ndarray      # [P] bool: nothing left after the confounds → NaN stats


@dataclass
class RegressionResult(OlsFit):
    """:class:`OlsFit` + permutation inference on one schedule."""

    p_fdr: np.ndarray = None            # [P] BH on p_unc (within these features)
    p_perm: np.ndarray = None           # [P] per-feature permutation p
    p_perm_fdr: np.ndarray = None       # [P] BH on p_perm
    p_perm_fwer: np.ndarray = None      # [P] max-T over these features
    max_abs_t_null: np.ndarray = None   # [n_perm] max |t*| over the (non-degenerate) features
    subset_max_null: dict = field(default_factory=dict)   # name → [n_perm] max over a subset
    scheme: str = RUNNER_SCHEME
    n_permutations: int = 0
    seed: int | None = None             # None when a pre-drawn schedule was supplied
    schedule_hash: str = ""


@dataclass(frozen=True)
class FamilyMember:
    """One feature set's share of a family, from a :class:`RegressionResult` on the family's schedule."""

    name: str                   # e.g. the block name
    t: np.ndarray               # [p] observed t of the member's features
    p_perm: np.ndarray          # [p] their per-feature permutation p
    max_abs_t_null: np.ndarray  # [n_perm] per-permutation max |t*| over exactly these features
    schedule_hash: str


@dataclass
class FamilyCorrection:
    """Family-wise p values, in member order (one array per member)."""

    p_perm_fdr: list            # BH on the concatenated p_perm, split back per member
    p_perm_fwer: list           # max-T over the union of the members' features
    max_abs_t_null: np.ndarray  # [n_perm] the family null (elementwise max of the members' nulls)
    n_tests: int
    schedule_hash: str


# --- schedules ----------------------------------------------------------------------------

def draw_schedule(n: int, n_permutations: int, seed: int) -> np.ndarray:
    """``[n_permutations, n]`` row permutations, deterministic given ``seed``.

    Row ``i`` is a permutation of ``0..n-1``; a permuted dataset takes row
    ``schedule[i, r]`` of the residuals as its row ``r`` (``R[schedule[i]]``).
    """
    if n < 2:
        raise RegressionError(f"a permutation schedule needs n >= 2 rows, got {n}")
    if n_permutations < 0:
        raise RegressionError(f"n_permutations must be >= 0, got {n_permutations}")
    rng = np.random.default_rng(seed)
    base = np.broadcast_to(np.arange(n), (n_permutations, n))
    return rng.permuted(base, axis=1)


def check_schedule(schedule, n: int) -> np.ndarray:
    """Validate a pre-drawn schedule: ``[n_perm, n]`` integers, each row a permutation of ``0..n-1``."""
    s = np.asarray(schedule)
    if s.ndim != 2 or s.shape[1] != n:
        raise RegressionError(f"schedule must be [n_perm, n={n}], got shape {s.shape}")
    if s.size and not np.issubdtype(s.dtype, np.integer):
        raise RegressionError(f"schedule must hold integer row indices, got dtype {s.dtype}")
    if s.size and not (np.sort(s, axis=1) == np.arange(n)).all():
        bad = int(np.flatnonzero(~(np.sort(s, axis=1) == np.arange(n)).all(axis=1))[0])
        raise RegressionError(f"schedule row {bad} is not a permutation of 0..{n - 1}")
    return s.astype(np.intp, copy=False)


def schedule_fingerprint(schedule) -> str:
    """A short hash identifying a schedule (family members must share it)."""
    s = np.ascontiguousarray(np.asarray(schedule, dtype=np.int64))
    h = hashlib.sha1(s.tobytes())
    h.update(str(s.shape).encode())
    return h.hexdigest()[:16]


# --- the design ---------------------------------------------------------------------------

@dataclass
class _Design:
    Q0: np.ndarray      # [n, k+1] orthonormal basis of [1, Z]
    q_x: np.ndarray     # [n] unit vector along M_Z x
    W: np.ndarray       # [n, k+2] = [Q0, q_x]: orthonormal basis of [1, x, Z]
    norm_xr: float      # ‖M_Z x‖
    x: np.ndarray       # [n] the outcome column (the outcome-shuffle scheme permutes it)
    n: int
    k: int
    df: int


def _as_matrix(X, what: str) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise RegressionError(f"{what} must be 2D [n_samples, columns], got shape {X.shape}")
    return X


def _design(x, Z, n: int, *, x_name: str, z_names) -> _Design:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size != n:
        raise RegressionError(f"{x_name} must be a vector of length n={n}, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise RegressionError(f"{x_name} contains non-finite values (drop incomplete rows first)")
    Z = np.zeros((n, 0)) if Z is None else _as_matrix(Z, "Z")
    if Z.shape[0] != n:
        raise RegressionError(f"Z has {Z.shape[0]} rows but X has {n}")
    if Z.size and not np.isfinite(Z).all():
        raise RegressionError("Z (confounds) contains non-finite values (drop incomplete rows first)")
    k = Z.shape[1]
    z_names = [f"Z[:, {j}]" for j in range(k)] if z_names is None else list(z_names)
    if len(z_names) != k:
        raise RegressionError(f"z_names has {len(z_names)} names for {k} confound columns")
    df = n - 2 - k
    if df < 1:
        raise RegressionError(f"n = {n} rows cannot fit an intercept, {x_name} and {k} confound(s): "
                              f"df = n − 2 − k = {df} < 1")
    D = np.column_stack([np.ones(n), x, Z])
    _check_rank(D, x_name, z_names)
    Q0, _ = np.linalg.qr(np.column_stack([np.ones(n), Z]))
    xr = x - Q0 @ (Q0.T @ x)
    norm_xr = float(np.linalg.norm(xr))
    q_x = xr / norm_xr
    return _Design(Q0=Q0, q_x=q_x, W=np.column_stack([Q0, q_x]), norm_xr=norm_xr, x=x, n=n, k=k, df=df)


def _check_rank(D: np.ndarray, x_name: str, z_names: list) -> None:
    """Hard error naming the culprit when ``[1, x, Z]`` is rank-deficient."""
    m = D.shape[1]
    norms = np.linalg.norm(D, axis=0)
    scaled = D / np.where(norms > 0, norms, 1.0)
    rank = int(np.linalg.matrix_rank(scaled))
    if rank == m:
        return
    names = [x_name, *z_names]
    cols = D[:, 1:]
    constant = [names[j] for j in range(cols.shape[1]) if np.ptp(cols[:, j]) == 0]
    if constant:
        why = (f"constant column(s) {constant} on these rows (collinear with the intercept; "
               "drop the confound or check the retained subjects)")
    else:
        why = (f"the columns {names} are linearly dependent (a confound duplicates another, or "
               f"{x_name} is a combination of the confounds)")
    raise RegressionError(f"design [1, {x_name}, confounds] is rank-deficient (rank {rank} of {m}): {why}")


def _degenerate(X: np.ndarray, ss: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(X), axis=0) if X.size else np.zeros(X.shape[1])
    return ss <= X.shape[0] * (_DEGENERATE_SCALE * np.maximum(scale, np.finfo(float).tiny)) ** 2


# --- the observed fit ----------------------------------------------------------------------

def ols_fit(X, x, Z=None, *, x_name: str = "x", z_names=None, groups=None) -> OlsFit:
    """Full-model OLS of every column of ``X`` on ``[1, x, Z]``; the statistics of ``x`` (module docstring)."""
    X = _check_X(X)
    _check_groups(groups, X.shape[0])
    des = _design(x, Z, X.shape[0], x_name=x_name, z_names=z_names)
    return _fit(X, des)[0]


def _check_X(X) -> np.ndarray:
    X = _as_matrix(X, "X")
    if X.shape[1] == 0:
        raise RegressionError("X has no feature columns")
    if not np.isfinite(X).all():
        raise RegressionError("X contains non-finite values; drop or impute upstream (the connectivity "
                              "adapter's inclusion filtering guarantees finite features)")
    return X


def _check_groups(groups, n: int) -> None:
    if groups is None:
        return
    g = np.asarray(groups, dtype=object)
    if g.shape != (n,):
        raise RegressionError(f"groups must have one entry per row (n={n}), got shape {g.shape}")
    vals, counts = np.unique(g.astype(str), return_counts=True)
    rep = vals[counts > 1]
    if rep.size:
        raise RegressionError(
            f"subject(s) {list(rep[:5])} appear in more than one row: paired / repeated-subject "
            "designs are out of scope for the v1 continuous regression (one row per subject; "
            "plain row shuffles are only exchangeable then)")


def _fit(X: np.ndarray, des: _Design) -> tuple[OlsFit, np.ndarray, np.ndarray]:
    """→ (fit, R = M_Z X, ss_R)."""
    R = X - des.Q0 @ (des.Q0.T @ X)
    ss_R = np.einsum("ij,ij->j", R, R)
    degen = _degenerate(X, ss_R)
    if degen.all():
        raise RegressionError(f"every one of the {X.shape[1]} features is constant after removing the "
                              "intercept and confounds — nothing to test")
    num = des.q_x @ R                                  # = b · ‖x_r‖
    E = R - np.outer(des.q_x, num)
    sse = np.einsum("ij,ij->j", E, E)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.sqrt(sse / des.df)
        b = num / des.norm_xr
        se = s / des.norm_xr
        t = num / s
        partial_r = t / np.sqrt(t ** 2 + des.df)
    partial_r = np.where(np.isinf(t), np.sign(t), partial_r)      # a perfect fit: |partial r| = 1
    p_unc = 2.0 * stats.t.sf(np.abs(t), des.df)
    for a in (b, se, t, partial_r, p_unc):
        a[degen] = np.nan
    fit = OlsFit(b=b, se=se, t=t, partial_r=partial_r, p_unc=p_unc, df=des.df, n=des.n,
                 n_confounds=des.k, degenerate=degen)
    return fit, R, ss_R


# --- permutations ------------------------------------------------------------------------------

def permuted_t_maps(X, x, Z=None, *, schedule, scheme: str = RUNNER_SCHEME, chunk: int | None = None,
                    x_name: str = "x", z_names=None):
    """Yield the permuted t maps ``[chunk, P]`` for ``schedule`` (last chunk may be short).

    ``scheme`` ∈ :data:`SCHEMES`; only ``"freedman_lane"`` is used by the runner
    (the others are validation-only, module docstring). Degenerate features come
    back NaN. ``chunk`` defaults to a size that keeps the transient product under
    ~128 MB; it never changes values.
    """
    X = _check_X(X)
    n, P = X.shape
    des = _design(x, Z, n, x_name=x_name, z_names=z_names)
    schedule = check_schedule(schedule, n)
    _, R, ss_R = _fit(X, des)
    degen = _degenerate(X, ss_R)
    yield from _t_maps(X, des, R, ss_R, degen, schedule, scheme, chunk)


def _t_maps(X, des: _Design, R, ss_R, degen, schedule, scheme, chunk):
    if scheme not in SCHEMES:
        raise RegressionError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    n_perm, n = schedule.shape
    P = X.shape[1]
    m = des.W.shape[1]
    if chunk is None:
        chunk = int(max(1, min(_PERM_CHUNK, _CHUNK_ELEMENTS // max(1, m * P))))
    elif int(chunk) < 1:
        raise RegressionError(f"chunk must be >= 1, got {chunk}")
    chunk = int(chunk)
    if scheme == "manly":
        Y = X - X.mean(axis=0)                         # intercept in the model: centring changes no t
        ss_Y = np.einsum("ij,ij->j", Y, Y)
    else:
        Y, ss_Y = R, ss_R
    for start in range(0, n_perm, chunk):
        perms = schedule[start:min(start + chunk, n_perm)]
        b = perms.shape[0]
        if scheme == "draper_stoneman":
            xp = des.x[perms]                          # [b, n] the shuffled outcome
            xr = xp - (xp @ des.Q0) @ des.Q0.T
            q = xr / np.linalg.norm(xr, axis=1, keepdims=True)
            num = q @ R                                # [b, P]
            sse = ss_R[None, :] - num ** 2
        else:
            inv = np.argsort(perms, axis=1)            # Wᵀ Y[π] = W[π⁻¹]ᵀ Y
            Wp = des.W[inv]                            # [b, n, m]
            A = (Wp.transpose(0, 2, 1).reshape(b * m, n) @ Y).reshape(b, m, P)
            num = A[:, -1, :]
            sse = ss_Y[None, :] - np.einsum("bmp,bmp->bp", A, A)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / np.sqrt(np.maximum(sse, 0.0) / des.df)
        t[:, degen] = np.nan
        yield t


def permutation_regression(
    X,
    x,
    Z=None,
    *,
    n_permutations: int = 10000,
    seed: int = 0,
    schedule=None,
    scheme: str = RUNNER_SCHEME,
    subsets: Mapping[str, Sequence[int]] | None = None,
    groups=None,
    chunk: int | None = None,
    x_name: str = "x",
    z_names=None,
) -> RegressionResult:
    """Full-model OLS + permutation inference for every column of ``X`` (module docstring).

    ``schedule`` — a pre-drawn ``[n_perm, n]`` index array (:func:`draw_schedule`)
    shared with other feature sets; when given, ``n_permutations`` / ``seed`` are
    ignored (``seed`` is recorded as None). ``subsets`` — name → feature indices;
    each gets its own per-permutation max-|t| null in ``subset_max_null`` (for
    :func:`family_correction`). ``groups`` — subject id per row; must be unique.
    """
    X = _check_X(X)
    n, P = X.shape
    _check_groups(groups, n)
    des = _design(x, Z, n, x_name=x_name, z_names=z_names)
    if schedule is None:
        schedule = draw_schedule(n, int(n_permutations), int(seed))
        used_seed = int(seed)
    else:
        schedule = check_schedule(schedule, n)
        used_seed = None
    n_perm = schedule.shape[0]
    if n_perm < 1:
        raise RegressionError("permutation inference needs at least one permutation")
    subsets = {str(k): _subset_index(v, P, k) for k, v in (subsets or {}).items()}

    fit, R, ss_R = _fit(X, des)
    reach = _reach(fit.t)
    count = np.zeros(P, dtype=np.int64)
    null = np.empty(n_perm)
    sub_null = {k: np.empty(n_perm) for k in subsets}
    start = 0
    for t in _t_maps(X, des, R, ss_R, fit.degenerate, schedule, scheme, chunk):
        abs_t = np.abs(t)
        count += (abs_t >= reach[None, :]).sum(axis=0)
        filled = np.nan_to_num(abs_t, nan=0.0)          # degenerate features never set a maximum
        stop = start + abs_t.shape[0]
        null[start:stop] = filled.max(axis=1)
        for k, idx in subsets.items():
            sub_null[k][start:stop] = filled[:, idx].max(axis=1) if idx.size else 0.0
        start = stop

    p_perm = add_one_p(count, n_perm)
    p_perm[fit.degenerate] = np.nan
    p_fwer = max_t_p(fit.t, null)
    return RegressionResult(
        b=fit.b, se=fit.se, t=fit.t, partial_r=fit.partial_r, p_unc=fit.p_unc, df=fit.df, n=fit.n,
        n_confounds=fit.n_confounds, degenerate=fit.degenerate,
        p_fdr=bh_nan(fit.p_unc), p_perm=p_perm, p_perm_fdr=bh_nan(p_perm), p_perm_fwer=p_fwer,
        max_abs_t_null=null, subset_max_null=sub_null, scheme=scheme, n_permutations=n_perm,
        seed=used_seed, schedule_hash=schedule_fingerprint(schedule),
    )


def _subset_index(idx, P: int, name) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.intp).ravel()
    if idx.size and (idx.min() < 0 or idx.max() >= P):
        raise RegressionError(f"subset {name!r} has feature indices outside 0..{P - 1}")
    if np.unique(idx).size != idx.size:
        raise RegressionError(f"subset {name!r} repeats a feature index")
    return idx


def _reach(stat):
    """``|stat| · (1 − _TIE_RTOL)``: a permuted value at or above this counts as reaching the observed."""
    return np.abs(stat) * (1.0 - _TIE_RTOL)


def max_t_p(t, null) -> np.ndarray:
    """Max-T FWER p: ``(1 + #{null ≥ |t|}) / (n_perm + 1)``; NaN where ``t`` is NaN."""
    t = np.asarray(t, dtype=float)
    null = np.sort(np.asarray(null, dtype=float))
    reach = _reach(t)
    ge = null.size - np.searchsorted(null, np.where(np.isfinite(reach), reach, np.inf), side="left")
    p = add_one_p(ge, null.size)
    p[np.isnan(t)] = np.nan
    return p


def bh_nan(p) -> np.ndarray:
    """:func:`~bcx_analyze.core.massuniv.benjamini_hochberg` with NaN kept NaN (NaN never counts as a test)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    out[ok] = benjamini_hochberg(p[ok])
    return out


# --- families -----------------------------------------------------------------------------------

def family_correction(members: Sequence[FamilyMember]) -> FamilyCorrection:
    """Family-wise BH on ``p_perm`` and max-T FWER over several feature sets on ONE schedule.

    Each member contributes its features' observed ``t`` and ``p_perm`` and its
    per-permutation max ``|t*|`` over exactly those features (a
    :class:`RegressionResult`'s ``subset_max_null`` entry, or ``max_abs_t_null``
    when the member is a whole block). The family null is the elementwise max of
    the members' nulls — valid only because every member was permuted with the
    same row order (checked via ``schedule_hash``). BH runs over the concatenated
    ``p_perm`` (NaN excluded); the max-T p of a feature is
    ``(1 + #{family null ≥ |t|}) / (n_perm + 1)``, so it is ≥ the feature's
    per-member max-T p whenever the family contains all of that member's features.
    """
    members = list(members)
    if not members:
        raise RegressionError("a family needs at least one member")
    hashes = {m.schedule_hash for m in members}
    if len(hashes) != 1:
        raise RegressionError(f"family members were permuted on different schedules {sorted(hashes)}; "
                              "a family null is only valid on one shared schedule")
    lengths = {np.asarray(m.max_abs_t_null).size for m in members}
    if len(lengths) != 1:
        raise RegressionError(f"family members have nulls of different lengths {sorted(lengths)}")
    sizes = []
    for m in members:
        t, p = np.asarray(m.t, dtype=float).ravel(), np.asarray(m.p_perm, dtype=float).ravel()
        if t.size != p.size:
            raise RegressionError(f"member {m.name!r}: t and p_perm differ in length")
        sizes.append(t.size)
    null = np.max(np.vstack([np.asarray(m.max_abs_t_null, dtype=float) for m in members]), axis=0)
    p_all = np.concatenate([np.asarray(m.p_perm, dtype=float).ravel() for m in members])
    fdr_all = bh_nan(p_all)
    splits = np.cumsum(sizes)[:-1]
    return FamilyCorrection(
        p_perm_fdr=list(np.split(fdr_all, splits)),
        p_perm_fwer=[max_t_p(np.asarray(m.t, dtype=float).ravel(), null) for m in members],
        max_abs_t_null=null,
        n_tests=int(np.isfinite(p_all).sum()),
        schedule_hash=hashes.pop(),
    )


# --- specification curves --------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    """One specification of a curve: data column ``y`` ~ ``x`` + ``Z`` (same ``n`` rows as every other)."""

    name: str
    y: np.ndarray               # [n] the data column (e.g. one feature)
    x: np.ndarray               # [n] the tested column (e.g. one version of the outcome)
    Z: np.ndarray | None        # [n, k] confounds (None or k = 0: none)
    z_names: Sequence[str] | None = None


@dataclass
class SpecCurve:
    """:func:`specification_curve`'s output, specifications in input order."""

    table: pd.DataFrame         # name, n, k, df, b, se, t, partial_r, p_unc, p_perm (one row per spec)
    T: np.ndarray               # [n_perm, S] permuted t, every spec on the ONE schedule
    schedule_hash: str
    n_permutations: int


@dataclass
class JointTest:
    """:func:`joint_test` on a subset of a curve's specifications (arrays in subset order)."""

    n_specs: int
    count: int                  # max over sign of #{t beyond ±t_crit(df)}
    count_sign: int             # −1 / +1 = the dominant direction; 0 = a tie
    n_negative: int
    n_positive: int
    p_count: float              # add-one permutation p of the count; 1 when the count is 0
    median_r: float             # median partial r = t / sqrt(t² + df)
    p_median: float             # two-sided (|median|) add-one permutation p
    p_fwer: np.ndarray          # [len(idx)] max-|T| within the subset
    t_crit: np.ndarray          # [len(idx)] two-sided critical t at alpha, each spec's own df
    df: np.ndarray              # [len(idx)]
    n_perm: int
    alpha: float
    nulls: dict                 # {"count", "median_r", "max_abs_t"}: [n_perm] each


def specification_curve(specs: Sequence[Spec], *, schedule, x_name: str = "x") -> SpecCurve:
    """Full-model statistics + Freedman–Lane permuted t for many specifications on ONE schedule.

    Every specification is the regression model ``y ~ 1 + x + Z`` on the same ``n`` rows.
    Specifications whose ``x`` and ``Z`` are identical (byte-equal arrays, so no key
    can group unlike designs) are fitted in ONE :func:`permuted_t_maps` call with
    their ``y`` as columns, groups in first-appearance order: each specification
    permutes the residuals of its OWN reduced model ``y ~ 1 + Z`` with the shared
    row order, so the columns of ``T`` are jointly permuted and any statistic over
    several specifications (:func:`joint_test`) has a valid null. ``p_perm`` is the
    add-one p with the module's tie rule. A non-finite permuted t (a degenerate
    specification) is an error.
    """
    specs = list(specs)
    if not specs:
        raise RegressionError("a specification curve needs at least one specification")
    n = np.asarray(specs[0].y).size
    schedule = check_schedule(schedule, n)
    n_perm = schedule.shape[0]
    if n_perm < 1:
        raise RegressionError("permutation inference needs at least one permutation")
    groups: dict = {}
    for i, s in enumerate(specs):
        y = np.asarray(s.y)
        if y.ndim != 1 or y.size != n:
            raise RegressionError(f"spec {s.name!r}: y must be a vector of length n={n}, got shape {y.shape}")
        groups.setdefault((_key(s.x), _key(s.Z)), []).append(i)
    T = np.full((n_perm, len(specs)), np.nan)
    obs = [None] * len(specs)
    for idx in groups.values():
        first = specs[idx[0]]
        X = np.column_stack([specs[i].y for i in idx])
        try:
            fit = ols_fit(X, first.x, first.Z, x_name=x_name, z_names=first.z_names)
            T[:, idx] = np.vstack(list(permuted_t_maps(X, first.x, first.Z, schedule=schedule, x_name=x_name,
                                                       z_names=first.z_names)))
        except RegressionError as err:
            raise RegressionError(f"spec(s) {[specs[i].name for i in idx]}: {err}") from err
        for j, i in enumerate(idx):
            obs[i] = {"name": specs[i].name, "n": int(fit.n), "k": int(fit.n_confounds), "df": int(fit.df),
                      "b": float(fit.b[j]), "se": float(fit.se[j]), "t": float(fit.t[j]),
                      "partial_r": float(fit.partial_r[j]), "p_unc": float(fit.p_unc[j])}
    if not np.isfinite(T).all():
        bad = [specs[i].name for i in np.flatnonzero(~np.isfinite(T).all(axis=0))]
        raise RegressionError(f"a permuted t is not finite for spec(s) {bad} (nothing left after the confounds?)")
    table = pd.DataFrame(obs)
    table["p_perm"] = add_one_p((np.abs(T) >= _reach(table["t"].to_numpy())[None, :]).sum(axis=0), n_perm)
    return SpecCurve(table=table, T=T, schedule_hash=schedule_fingerprint(schedule), n_permutations=n_perm)


def _key(a) -> tuple:
    """Byte identity of an array (None = no confounds), for grouping specifications."""
    if a is None:
        return (None,)
    a = np.ascontiguousarray(np.asarray(a, dtype=float))
    return (a.shape, a.tobytes())


def joint_test(curve: SpecCurve, idx, *, alpha: float = 0.05) -> JointTest:
    """The joint test over the specifications ``idx`` of ``curve`` (one shared schedule).

    - **count** = max over sign of #{specs with t < −t_crit} / #{t > +t_crit}, t_crit
      the two-sided ``alpha`` critical t at each spec's own df; its permutation p
      ``(1 + #{count* ≥ count}) / (n_perm + 1)``, and ``p = 1`` when the observed
      count is 0 (nothing to explain). ``count_sign`` names the dominant direction
      (0 = as many negative as positive). With highly correlated specifications the
      count null piles up at 0 and at ``len(idx)``, so ``p_count`` cannot fall below
      the share of permutations in which every spec is significant.
    - **median partial r** with the two-sided add-one p on ``|median|``.
    - **max-T** within the subset: ``p_fwer`` per member.

    Ties use the module's rule (a permuted |median| within 1e-10 relative of the
    observed reaches it).
    """
    if not 0.0 < alpha < 1.0:
        raise RegressionError(f"alpha must be in (0, 1), got {alpha}")
    idx = _subset_index(idx, curve.T.shape[1], "joint_test idx")
    if idx.size == 0:
        raise RegressionError("a joint test needs at least one specification")
    df = curve.table["df"].to_numpy(dtype=float)[idx]
    t0 = curve.table["t"].to_numpy(dtype=float)[idx]
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    n_perm = curve.T.shape[0]
    Tp = curve.T[:, idx]
    neg, pos = _sig_counts(Tp, tcrit[None, :])
    count = np.maximum(neg, pos)
    neg0, pos0 = (int(v) for v in _sig_counts(t0, tcrit))
    count0 = max(neg0, pos0)
    p_count = 1.0 if count0 == 0 else float(add_one_p((count >= count0).sum(), n_perm))
    sign = 0 if neg0 == pos0 else (-1 if neg0 > pos0 else 1)
    R = Tp / np.sqrt(Tp ** 2 + df[None, :])
    med = np.median(R, axis=1)
    r0 = t0 / np.sqrt(t0 ** 2 + df)
    med0 = float(np.median(r0))
    p_med = float(add_one_p((np.abs(med) >= _reach(med0)).sum(), n_perm))
    maxt = np.abs(Tp).max(axis=1)
    return JointTest(n_specs=int(idx.size), count=count0, count_sign=sign, n_negative=neg0, n_positive=pos0,
                     p_count=p_count, median_r=med0, p_median=p_med, p_fwer=max_t_p(t0, maxt), t_crit=tcrit,
                     df=df.astype(int), n_perm=int(n_perm), alpha=float(alpha),
                     nulls={"count": count, "median_r": med, "max_abs_t": maxt})


def _sig_counts(t: np.ndarray, tcrit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (t < -tcrit).sum(axis=-1), (t > tcrit).sum(axis=-1)


# --- influence ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Influence:
    """:func:`influence`'s summaries — no row index and no per-row values."""

    n: int
    k: int
    p_params: int               # 2 + k (intercept, x, confounds)
    partial_r: float            # the full fit's partial r of x
    max_cooks_d: float
    cooks_threshold: float      # 4 / n
    n_cooks_gt_threshold: int
    leverage_of_max_d: float    # the hat value of the max-D row
    max_abs_dfbetas: float      # DFBETAS of x
    dfbetas_at_max: float       # its signed value
    dfbetas_threshold: float    # 2 / sqrt(n)
    n_dfbetas_gt_threshold: int
    dfbetas_of_max_d_subject: float
    same_subject: bool          # the max-|DFBETAS| row is the max-D row
    loo_n: int                  # the refit without the max-D row
    loo_partial_r: float
    loo_t: float
    loo_df: int
    loo_p: float                # parametric two-sided
    loo_change: float           # loo_partial_r − partial_r


def influence(y, x, Z=None) -> Influence:
    """OLS influence diagnostics of one column ``y`` in the full model ``y ~ 1 + x + Z``.

    Cook's D over all ``p = 2 + k`` parameters, ``e² h / (p s² (1 − h)²)`` (threshold
    4/n); DFBETAS of the ``x`` coefficient, ``(b − b₍ᵢ₎) / (s₍ᵢ₎ sqrt[(DᵀD)⁻¹]ₓₓ)``
    (threshold 2/√n), with the leave-one-out ``s₍ᵢ₎`` in closed form; and the full
    model refitted without the max-D row. Only summaries are returned (which row is
    never said). A row with leverage 1 (fitted exactly, so leaving it out is
    undefined) is an error.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise RegressionError(f"y must be a vector, got shape {y.shape}")
    n = y.size
    Z = np.zeros((n, 0)) if Z is None else _as_matrix(Z, "Z")
    full = ols_fit(y[:, None], x, Z)                    # validates x, Z, rank, df and finiteness
    x = np.asarray(x, dtype=float)
    D = np.column_stack([np.ones(n), x, Z])
    p = D.shape[1]
    if n - p - 1 < 1:
        raise RegressionError(f"n = {n} rows leave no residual df once a row is left out ({p} parameters)")
    XtXi = np.linalg.inv(D.T @ D)
    beta = XtXi @ (D.T @ y)
    e = y - D @ beta
    DX = D @ XtXi
    h = np.einsum("ij,ij->i", DX, D)
    if (1 - h).min() <= 1e-12:
        raise RegressionError("a row has leverage 1 (fitted exactly); leave-one-out diagnostics are undefined")
    s2 = float(e @ e) / (n - p)
    cooks = e ** 2 * h / (p * s2 * (1 - h) ** 2)
    s2_i = ((n - p) * s2 - e ** 2 / (1 - h)) / (n - p - 1)
    dfbetas = DX[:, 1] * e / (1 - h) / np.sqrt(s2_i * XtXi[1, 1])
    imax, jmax = int(np.argmax(cooks)), int(np.argmax(np.abs(dfbetas)))
    keep = np.arange(n) != imax
    loo = ols_fit(y[keep][:, None], x[keep], Z[keep])
    return Influence(
        n=n, k=Z.shape[1], p_params=p, partial_r=float(full.partial_r[0]), max_cooks_d=float(cooks[imax]),
        cooks_threshold=4.0 / n, n_cooks_gt_threshold=int((cooks > 4.0 / n).sum()),
        leverage_of_max_d=float(h[imax]), max_abs_dfbetas=float(abs(dfbetas[jmax])),
        dfbetas_at_max=float(dfbetas[jmax]), dfbetas_threshold=2.0 / math.sqrt(n),
        n_dfbetas_gt_threshold=int((np.abs(dfbetas) > 2.0 / math.sqrt(n)).sum()),
        dfbetas_of_max_d_subject=float(dfbetas[imax]), same_subject=bool(imax == jmax),
        loo_n=n - 1, loo_partial_r=float(loo.partial_r[0]), loo_t=float(loo.t[0]), loo_df=int(loo.df),
        loo_p=float(loo.p_unc[0]), loo_change=float(loo.partial_r[0] - full.partial_r[0]),
    )
