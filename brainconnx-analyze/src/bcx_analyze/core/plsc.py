"""PLS correlation (PLSC) — mean-centred task PLS and behavioural PLS (D2 amendment).

Generic numpy: operates on plain arrays, knows nothing about connectivity. The
McIntosh tradition (McIntosh & Lobaugh 2004; Krishnan et al. 2011, *NeuroImage*
56:455), matching what ``pyls`` reports where the two differ in detail. It is
**inferential / descriptive, not predictive** — there is no cross-validation;
significance comes from permutations, stability from bootstraps.

**The decomposition.** One small matrix summarises "brain × design" and its SVD
``M = U diag(s) Vᵀ`` splits it into latent variables (LVs):

- **task mode** (mean-centred) — ``M`` = the per-condition means of ``X`` minus
  the mean of those condition means (``C × P``). Its rows sum to zero, so its rank
  is at most ``C − 1``: with **two conditions there is exactly one LV**. ``pyls``
  also returns the second, zero-singular-value LV (reported with p = 1); it carries
  no covariance and is dropped here.
- **behavioural mode** — within each stratum ``g`` (a condition or group; one
  stratum when none is given), z-score the columns of ``X`` and ``Y`` (``ddof=1``)
  and form the correlation matrix ``R_g = Z_Yᵀ Z_X / (n_g − 1)`` (``Q × P``);
  stack the strata (stratum-major) into ``M`` (``G·Q × P``).

``U`` holds the **design saliences** (task: one weight per condition) or
**behaviour saliences** (one per stratum × Y column), ``V`` the **brain
saliences** (``P × L``, unit columns), ``s`` the singular values; each LV's
**% covariance** is ``s² / Σs²``.

**Retained LVs.** ``s > tol · s.max()`` with ``tol = max(M.shape) · eps`` —
numpy's own ``matrix_rank`` rule, i.e. "non-zero up to floating-point noise" —
and, in task mode, at most ``C − 1`` LVs: the mean-centred ``M``'s rows sum to
zero, so its rank is at most ``C − 1`` exactly. The cap matters when ``X`` sits
far from zero (EC self-connections ≈ −0.5 with ~1e-3 spread): the condition
means then cancel imperfectly and the structurally-zero LV comes back at
~1e-16 — above a tolerance scaled to ``M`` itself (seen on raw ``ec_self``).
``X`` is also centred on its column grand mean before
``M`` is formed (``M`` is unchanged in exact arithmetic; the cancellation error
shrinks). The count ``L`` is fixed on the observed data; permutations and
bootstraps use their first ``L`` LVs.

**Signs (deterministic).** An SVD's signs are arbitrary. Task mode: each LV is
flipped so the **last condition's** design salience is > 0 (conditions are in
sorted order, so with the runner's codes 0 = the first folder / 1 = the second,
"LV positive = higher in the second condition"). Behavioural mode: each LV's
behaviour saliences **sum** to > 0. When that reference is zero, the
largest-magnitude entry of ``U`` decides instead.

**Scores.** Brain scores = ``X @ V`` per row, on the ``X`` given (not z-scored —
McIntosh / ``pyls``). Task design scores = per-condition mean brain score minus
the grand mean of those means (= ``U·s``; the "design score" PLSC papers
report). Behavioural **LV correlations** = per stratum, corr(brain score, each Y
column).

**Permutation test** of the singular values (``n_perm``; 2000 is common in published PLSC):

- task — conditions relabelled with
  :func:`~bcx_analyze.core.cvperm.permute_labels_within_groups` (paired: each
  subject's labels swapped or kept; unpaired: shuffled across subjects; a local
  equivalent for > 2 conditions), ``M`` and ``s`` recomputed;
- behavioural — ``Y`` rows permuted within each stratum.

Each permuted decomposition is Procrustes-rotated onto the observed design
saliences before its singular values are read (McIntosh / ``pyls`` default):
``s_perm = column norms of diag(s_p) · R``. With one LV the rotation is a sign
flip and ``s_perm`` is the plain singular value. ``p = (1 + #{s_perm ≥ s_obs}) /
(n_perm + 1)`` — the add-one convention of :mod:`bcx_analyze.core.permutation`,
so ``p ≥ 1 / (n_perm + 1)`` and never 0.

**Bootstrap** (``n_boot``; 2000 is common): resample **subjects** with replacement —
paired (every subject in every condition / stratum): a drawn subject brings all
of its rows; unpaired (one row per subject): resample within each condition /
stratum, keeping its size. A resample leaving a condition with fewer than 2
distinct subjects (behavioural: fewer than 3, or a constant ``Y`` column) is
redrawn and counted (``n_boot_redrawn``). Each resample's decomposition is
aligned to the observed one with :func:`scipy.linalg.orthogonal_procrustes` on
the **design / behaviour saliences** (small and stable; with one LV this is a
sign flip), then:

- **BSR** (bootstrap ratio) = ``(V·s) / sd_boot(aligned V_b·s_b)`` per feature
  and LV (``ddof=1``; accumulated as shifted running sums, so the ``n_boot × P``
  matrix is never held). Read like a z-score; ``|BSR| > 2.58`` ≈ ``p < .01``.
- **percentile CIs** (level ``ci``) of the task design scores or the behavioural
  LV correlations, computed — McIntosh's convention — by applying the
  **observed** brain saliences ``V`` to each resample.

Permutations and bootstraps draw from two independent child streams of
``numpy.random.SeedSequence(seed)``, so changing ``n_perm`` never changes the
bootstrap. Deterministic given ``seed``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes

from bcx_analyze.core.cvperm import permute_labels_within_groups
from bcx_analyze.core.permutation import add_one_p

MODES = ("task", "behavioural")
DESIGNS = ("paired", "unpaired")
MIN_ROWS = {"task": 2, "behavioural": 3}   # per condition / stratum (a 2-point correlation is ±1)
MAX_REDRAWS = 1000                         # consecutive invalid bootstrap resamples before giving up


class PlscError(Exception):
    """The input cannot support a PLSC decomposition."""


@dataclass
class PlscResult:
    """One PLSC run (``L`` retained LVs, ``P`` features, ``n`` rows).

    ``levels`` are the condition values (task) or stratum values (behavioural),
    in sorted order — the row order of ``design_saliences`` (task) and the
    stratum-major block order of the behavioural matrices (``len(levels) ×
    len(y_columns)`` rows). ``design_scores`` is set in task mode, ``lv_corr`` in
    behavioural mode; ``ci_lo`` / ``ci_hi`` have the shape of whichever is set.
    """

    mode: str
    design: str                       # 'paired' | 'unpaired' (the subject structure)
    levels: list                      # condition / stratum values, sorted
    y_columns: list                   # behavioural Y column names ([] in task mode)
    singular_values: np.ndarray       # [L]
    pct_covariance: np.ndarray        # [L]  s² / Σs² (percent)
    design_saliences: np.ndarray      # [C, L] task / [G·Q, L] behavioural
    brain_saliences: np.ndarray       # [P, L]  unit columns
    brain_scores: np.ndarray          # [n, L]  X @ V
    design_scores: np.ndarray | None  # [C, L]  task
    lv_corr: np.ndarray | None        # [G·Q, L] behavioural
    ci_lo: np.ndarray                 # like design_scores / lv_corr
    ci_hi: np.ndarray
    p_perm: np.ndarray                # [L]
    null_singular_values: np.ndarray  # [n_perm, L]
    bsr: np.ndarray                   # [P, L]
    boot_se: np.ndarray               # [P, L]  sd of the aligned V_b·s_b
    tol: float                        # relative retention tolerance used
    n_permutations: int
    n_bootstraps: int
    n_boot_redrawn: int
    ci: float
    seed: int

    @property
    def n_lvs(self) -> int:
        return int(self.singular_values.size)


# --- public entry points -------------------------------------------------------

def task_pls(
    X,
    conditions,
    subjects,
    *,
    n_perm: int = 2000,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> PlscResult:
    """Mean-centred task PLS of ``X`` (rows × P) over ``conditions`` (see module docstring).

    ``subjects`` gives each row's subject: paired (every subject once in every
    condition) and unpaired (one row per subject) designs are detected; any other
    structure is an error.
    """
    X = _check_X(X)
    codes, levels = _codes(conditions, X.shape[0], "conditions")
    C = len(levels)
    if C < 2:
        raise PlscError(f"task PLS needs >= 2 conditions, got {C} ({levels})")
    _check_min_rows(codes, levels, MIN_ROWS["task"], "condition")
    subj = _subject_codes(subjects, X.shape[0])
    design = subject_design(subj, codes, C)
    _check_ci(ci)

    Xc = X - X.mean(axis=0)            # same M in exact arithmetic; less cancellation error
    M = _task_matrix(Xc, codes, C)
    U, s, V, tol = _decompose(M, max_rank=C - 1)
    U, V = _orient(U, V, "task")
    L = s.size
    scores = X @ V
    design_scores = _task_matrix(scores, codes, C)            # = U·s

    seq = np.random.SeedSequence(seed)
    perm_rng, boot_rng = (np.random.default_rng(c) for c in seq.spawn(2))

    null = np.empty((n_perm, L))
    for i in range(n_perm):
        pc = permute_conditions(codes, subj, perm_rng)
        Up, sp, _ = _svd(_task_matrix(Xc, pc, C))
        null[i] = _rotated_s(U, Up, sp, L)

    rows_of = _rows_by_subject(subj)
    VS = V * s
    acc = _ShiftedMoments(VS)
    boot_eff = np.empty((n_boot, C, L))
    redrawn = 0
    for b in range(n_boot):
        rows, extra = _valid_draw(
            lambda: bootstrap_rows(subj, codes, design, boot_rng, rows_of=rows_of),
            lambda r: _enough_subjects(subj[r], codes[r], C, MIN_ROWS["task"]),
        )
        redrawn += extra
        Xb, cb = X[rows], codes[rows]
        Ub, sb, Vb = _svd(_task_matrix(Xc[rows], cb, C))
        acc.add(_aligned_vs(U, Ub, sb, Vb, L))
        boot_eff[b] = _task_matrix(Xb @ V, cb, C)

    lo, hi = _percentile_ci(boot_eff, ci, design_scores.shape)
    se = acc.sd()
    return PlscResult(
        mode="task", design=design, levels=levels, y_columns=[],
        singular_values=s, pct_covariance=_pct(s),
        design_saliences=U, brain_saliences=V, brain_scores=scores,
        design_scores=design_scores, lv_corr=None, ci_lo=lo, ci_hi=hi,
        p_perm=_perm_p(null, s), null_singular_values=null,
        bsr=_ratio(VS, se), boot_se=se, tol=tol,
        n_permutations=int(n_perm), n_bootstraps=int(n_boot), n_boot_redrawn=redrawn,
        ci=float(ci), seed=int(seed),
    )


def behavioural_pls(
    X,
    Y,
    subjects,
    strata=None,
    *,
    y_columns=None,
    n_perm: int = 2000,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> PlscResult:
    """Behavioural PLS of ``X`` (rows × P) against ``Y`` (rows × Q) (see module docstring).

    ``strata`` (optional, one value per row) splits the rows into groups /
    conditions whose correlation matrices are stacked; ``None`` is one stratum.
    ``y_columns`` names ``Y``'s columns (default ``y0, y1, …``). A constant ``Y``
    column within a stratum is an error (its correlation is undefined); a
    constant ``X`` column contributes a zero correlation (salience 0, BSR NaN).
    """
    X = _check_X(X)
    n = X.shape[0]
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[0] != n:
        raise PlscError(f"Y must be [n_rows={n}, Q], got shape {Y.shape}")
    if Y.shape[1] < 1:
        raise PlscError("Y has no columns")
    if not np.isfinite(Y).all():
        raise PlscError("Y contains non-finite values (drop incomplete rows first)")
    Q = Y.shape[1]
    y_columns = [f"y{q}" for q in range(Q)] if y_columns is None else list(y_columns)
    if len(y_columns) != Q:
        raise PlscError(f"y_columns has {len(y_columns)} names for {Q} Y columns")
    codes, levels = _codes(np.zeros(n, dtype=int) if strata is None else strata, n, "strata")
    G = len(levels)
    _check_min_rows(codes, levels, MIN_ROWS["behavioural"], "stratum")
    subj = _subject_codes(subjects, n)
    design = subject_design(subj, codes, G)
    _check_ci(ci)
    for g, lev in enumerate(levels):
        rows = codes == g
        flat_y = [y_columns[q] for q in range(Q) if np.ptp(Y[rows, q]) == 0]
        if flat_y:
            raise PlscError(f"Y column(s) {flat_y} are constant within stratum {lev!r}; "
                            "their correlation with X is undefined")
        if not np.ptp(X[rows], axis=0).any():
            raise PlscError(f"every X column is constant within stratum {lev!r}")

    M = _behav_matrix(X, Y, codes, G)
    U, s, V, tol = _decompose(M)
    U, V = _orient(U, V, "behavioural")
    L = s.size
    scores = X @ V
    lv_corr = _behav_matrix(scores, Y, codes, G)

    seq = np.random.SeedSequence(seed)
    perm_rng, boot_rng = (np.random.default_rng(c) for c in seq.spawn(2))

    # Permutation: X's z-scores are permutation-invariant, so precompute them.
    strata_rows = [np.flatnonzero(codes == g) for g in range(G)]
    Zx = [_zscore(X[r]) for r in strata_rows]
    Zy = [_zscore(Y[r]) for r in strata_rows]
    null = np.empty((n_perm, L))
    for i in range(n_perm):
        Mp = np.vstack([
            Zy[g][perm_rng.permutation(r.size)].T @ Zx[g] / (r.size - 1)
            for g, r in enumerate(strata_rows)
        ])
        Up, sp, _ = _svd(Mp)
        null[i] = _rotated_s(U, Up, sp, L)

    rows_of = _rows_by_subject(subj)
    VS = V * s
    acc = _ShiftedMoments(VS)
    boot_eff = np.empty((n_boot,) + lv_corr.shape)
    redrawn = 0

    def valid(r):
        if not _enough_subjects(subj[r], codes[r], G, MIN_ROWS["behavioural"]):
            return False
        cr = codes[r]
        return all(np.ptp(Y[r][cr == g], axis=0).all() and np.ptp(X[r][cr == g], axis=0).any()
                   for g in range(G))

    for b in range(n_boot):
        rows, extra = _valid_draw(
            lambda: bootstrap_rows(subj, codes, design, boot_rng, rows_of=rows_of), valid,
        )
        redrawn += extra
        Xb, Yb, cb = X[rows], Y[rows], codes[rows]
        Ub, sb, Vb = _svd(_behav_matrix(Xb, Yb, cb, G))
        acc.add(_aligned_vs(U, Ub, sb, Vb, L))
        boot_eff[b] = _behav_matrix(Xb @ V, Yb, cb, G)

    lo, hi = _percentile_ci(boot_eff, ci, lv_corr.shape)
    se = acc.sd()
    return PlscResult(
        mode="behavioural", design=design, levels=levels, y_columns=y_columns,
        singular_values=s, pct_covariance=_pct(s),
        design_saliences=U, brain_saliences=V, brain_scores=scores,
        design_scores=None, lv_corr=lv_corr, ci_lo=lo, ci_hi=hi,
        p_perm=_perm_p(null, s), null_singular_values=null,
        bsr=_ratio(VS, se), boot_se=se, tol=tol,
        n_permutations=int(n_perm), n_bootstraps=int(n_boot), n_boot_redrawn=redrawn,
        ci=float(ci), seed=int(seed),
    )


# --- public building blocks (tested directly) -----------------------------------

def subject_design(subject_codes, level_codes, n_levels: int) -> str:
    """``'paired'`` if every subject has exactly one row in every level, ``'unpaired'``
    if every subject has exactly one row overall; anything else is a :class:`PlscError`."""
    subject_codes = np.asarray(subject_codes)
    level_codes = np.asarray(level_codes)
    n_subj = int(subject_codes.max()) + 1 if subject_codes.size else 0
    table = np.zeros((n_subj, n_levels), dtype=int)
    np.add.at(table, (subject_codes, level_codes), 1)
    if (table == 1).all():
        return "paired"
    if (table.sum(axis=1) == 1).all():
        return "unpaired"
    raise PlscError(
        "subjects must appear either once in every condition/stratum (paired) or exactly "
        "once overall (unpaired); this input mixes the two or repeats a subject within one"
    )


def permute_conditions(codes, subject_codes, rng) -> np.ndarray:
    """Null-preserving relabelling of condition codes, respecting subjects.

    Two conditions: :func:`~bcx_analyze.core.cvperm.permute_labels_within_groups`
    (paired: each subject's two labels swapped or kept; unpaired: shuffled across
    subjects). More than two: paired → each subject's labels permuted among its
    own rows; unpaired → shuffled across subjects. A subject never gains or loses
    a condition, so the design is preserved.
    """
    codes = np.asarray(codes)
    subject_codes = np.asarray(subject_codes)
    if np.unique(codes).size == 2:
        return permute_labels_within_groups(codes, subject_codes, rng)
    if subject_design(subject_codes, codes, int(codes.max()) + 1) == "unpaired":
        return codes[rng.permutation(codes.size)]
    out = codes.copy()
    for rows in _rows_by_subject(subject_codes):
        out[rows] = codes[rows][rng.permutation(rows.size)]
    return out


def bootstrap_rows(subject_codes, level_codes, design: str, rng, *, rows_of=None) -> np.ndarray:
    """One bootstrap resample of **subjects**, returned as row indices.

    ``paired``: draw ``n_subjects`` subjects with replacement; each brings all of
    its rows (so a pair never splits). ``unpaired``: within each level, draw that
    level's rows (= subjects) with replacement, keeping the level's size.
    No validity check here — callers redraw (see the module docstring).
    """
    subject_codes = np.asarray(subject_codes)
    level_codes = np.asarray(level_codes)
    if design == "paired":
        rows_of = _rows_by_subject(subject_codes) if rows_of is None else rows_of
        drawn = rng.integers(0, len(rows_of), size=len(rows_of))
        return np.concatenate([rows_of[k] for k in drawn])
    if design == "unpaired":
        parts = []
        for g in np.unique(level_codes):
            rows = np.flatnonzero(level_codes == g)
            parts.append(rows[rng.integers(0, rows.size, size=rows.size)])
        return np.concatenate(parts)
    raise PlscError(f"design must be one of {DESIGNS}, got {design!r}")


def align_to_reference(U_ref, U_b, VS_b) -> np.ndarray:
    """Rotate a resample's ``V_b·s_b`` (``P × L``) onto the reference LVs.

    ``R`` = :func:`scipy.linalg.orthogonal_procrustes` ``(U_b, U_ref)`` — the
    orthogonal ``L × L`` matrix making ``U_b @ R`` closest to ``U_ref`` — is
    applied to ``VS_b``. With one LV, ``R`` is ±1: a sign-flipped resample is
    flipped back.
    """
    R, _ = orthogonal_procrustes(np.asarray(U_b, float), np.asarray(U_ref, float))
    return np.asarray(VS_b, float) @ R


# --- matrices -------------------------------------------------------------------

def _task_matrix(X: np.ndarray, codes: np.ndarray, C: int) -> np.ndarray:
    """Per-condition means minus the mean of those means → ``[C, P]``."""
    A = np.zeros((C, codes.size))
    A[codes, np.arange(codes.size)] = 1.0
    means = (A @ X) / A.sum(axis=1)[:, None]
    return means - means.mean(axis=0)


def _zscore(A: np.ndarray) -> np.ndarray:
    """Column z-scores (``ddof=1``); a constant column becomes zeros."""
    Z = A - A.mean(axis=0)
    sd = A.std(axis=0, ddof=1)
    return np.divide(Z, sd, out=np.zeros_like(Z), where=sd > 0)


def _behav_matrix(X: np.ndarray, Y: np.ndarray, codes: np.ndarray, G: int) -> np.ndarray:
    """Stacked per-stratum correlations ``Z_Yᵀ Z_X / (n_g − 1)`` → ``[G·Q, P]``."""
    blocks = []
    for g in range(G):
        rows = codes == g
        n_g = int(rows.sum())
        blocks.append(_zscore(Y[rows]).T @ _zscore(X[rows]) / (n_g - 1))
    return np.vstack(blocks)


# --- SVD, orientation, alignment ------------------------------------------------

def _svd(M: np.ndarray):
    """``U [k, k], s [k], V [P, k]`` with ``k = min(M.shape)`` (``full_matrices=False``)."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U, s, Vt.T


def _decompose(M: np.ndarray, max_rank: int | None = None):
    U, s, V = _svd(M)
    if not s.size or not np.isfinite(s).all() or s[0] <= 0:
        raise PlscError("the PLSC matrix is zero: no condition difference / no X–Y "
                        "correlation to decompose (identical conditions?)")
    tol = max(M.shape) * np.finfo(float).eps
    keep = s > tol * s[0]
    if max_rank is not None:
        keep[max_rank:] = False                  # structural rank bound (task: C − 1)
    return U[:, keep], s[keep], V[:, keep], float(tol)


def _orient(U: np.ndarray, V: np.ndarray, mode: str):
    """Flip each LV to the deterministic sign rule (module docstring)."""
    U, V = U.copy(), V.copy()
    for j in range(U.shape[1]):
        ref = U[-1, j] if mode == "task" else U[:, j].sum()
        if abs(ref) <= 1e-12 * np.abs(U[:, j]).max():
            ref = U[np.argmax(np.abs(U[:, j])), j]
        if ref < 0:
            U[:, j] *= -1
            V[:, j] *= -1
    return U, V


def _rotated_s(U_ref: np.ndarray, U_p: np.ndarray, s_p: np.ndarray, L: int) -> np.ndarray:
    """Procrustes-rotated permuted singular values (column norms of ``diag(s_p)·R``).

    ``V_p`` has orthonormal columns, so ``‖V_p diag(s_p) R e_l‖ = ‖diag(s_p) R e_l‖``
    — no ``P``-sized product is needed.
    """
    R, _ = orthogonal_procrustes(U_p[:, :L], U_ref)
    return np.linalg.norm(s_p[:L, None] * R, axis=0)


def _aligned_vs(U_ref, U_b, s_b, V_b, L) -> np.ndarray:
    return align_to_reference(U_ref, U_b[:, :L], V_b[:, :L] * s_b[:L])


# --- resampling helpers -----------------------------------------------------------

def _rows_by_subject(subject_codes: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(subject_codes, kind="stable")
    bounds = np.flatnonzero(np.diff(subject_codes[order])) + 1
    return np.split(order, bounds)


def _enough_subjects(subj: np.ndarray, codes: np.ndarray, n_levels: int, minimum: int) -> bool:
    for g in range(n_levels):
        if np.unique(subj[codes == g]).size < minimum:
            return False
    return True


def _valid_draw(draw, valid):
    """Redraw until ``valid``; returns ``(rows, n_redrawn)``."""
    for extra in range(MAX_REDRAWS):
        rows = draw()
        if valid(rows):
            return rows, extra
    raise PlscError(f"{MAX_REDRAWS} consecutive bootstrap resamples were degenerate "
                    "(too few distinct subjects or a constant column per condition)")


class _ShiftedMoments:
    """Running sd over resamples, shifted by the observed value for numerical stability."""

    def __init__(self, shift: np.ndarray):
        self.shift = shift
        self.n = 0
        self.s1 = np.zeros_like(shift)
        self.s2 = np.zeros_like(shift)

    def add(self, x: np.ndarray) -> None:
        d = x - self.shift
        self.n += 1
        self.s1 += d
        self.s2 += d * d

    def sd(self) -> np.ndarray:
        if self.n < 2:
            return np.full_like(self.shift, np.nan)
        var = (self.s2 - self.s1 ** 2 / self.n) / (self.n - 1)
        return np.sqrt(np.clip(var, 0.0, None))


# --- small helpers ----------------------------------------------------------------

def _check_X(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise PlscError(f"X must be 2D [rows, P], got shape {X.shape}")
    if X.shape[1] < 1 or X.shape[0] < 2:
        raise PlscError(f"X is too small: shape {X.shape}")
    if not np.isfinite(X).all():
        raise PlscError("X contains non-finite values; PLSC needs complete features")
    if not np.ptp(X, axis=0).any():
        raise PlscError("every X column is constant; there is nothing to decompose")
    return X


def _codes(values, n: int, what: str):
    values = np.asarray(values)
    if values.shape != (n,):
        raise PlscError(f"{what} must have one value per row ({n}), got shape {values.shape}")
    if pd.isna(pd.Series(values)).any():
        raise PlscError(f"{what} contains missing values")
    levels, codes = np.unique(values, return_inverse=True)
    return codes.astype(int), levels.tolist()


def _subject_codes(subjects, n: int) -> np.ndarray:
    subjects = np.asarray(subjects, dtype=object)
    if subjects.shape != (n,):
        raise PlscError(f"subjects must have one value per row ({n}), got shape {subjects.shape}")
    codes, _ = pd.factorize(pd.Series(subjects).astype(str))
    return codes.astype(int)


def _check_min_rows(codes, levels, minimum: int, what: str) -> None:
    counts = np.bincount(codes, minlength=len(levels))
    small = [lev for lev, c in zip(levels, counts) if c < minimum]
    if small:
        raise PlscError(f"{what}(s) {small} have fewer than {minimum} rows")


def _check_ci(ci: float) -> None:
    if not 0 < ci < 1:
        raise PlscError(f"ci must lie in (0, 1), got {ci}")


def _pct(s: np.ndarray) -> np.ndarray:
    return 100.0 * s ** 2 / np.sum(s ** 2)


def _perm_p(null: np.ndarray, s: np.ndarray) -> np.ndarray:
    if null.shape[0] == 0:
        return np.full(s.size, np.nan)
    return add_one_p((null >= s[None, :]).sum(axis=0), null.shape[0])


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan)
    np.divide(num, den, out=out, where=np.isfinite(den) & (den > 0))
    return out


def _percentile_ci(boot: np.ndarray, ci: float, shape) -> tuple[np.ndarray, np.ndarray]:
    if boot.shape[0] == 0:
        return np.full(shape, np.nan), np.full(shape, np.nan)
    tail = 100.0 * (1.0 - ci) / 2.0
    return np.percentile(boot, tail, axis=0), np.percentile(boot, 100.0 - tail, axis=0)
