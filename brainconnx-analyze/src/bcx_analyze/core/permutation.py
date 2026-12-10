"""Subject-grouped permutation engine (interface ③ core; shared later with NBS).

Builds an empirical null for the mass-univariate t-map by relabelling the data
in a way the null hypothesis makes exchangeable, recomputing the whole t-map
each permutation. The design is detected the same way as
:mod:`bcx_analyze.core.massuniv`:

- **paired → within-subject sign flip.** Under "no condition effect" the two
  sessions are exchangeable, so flipping the sign of a subject's paired
  difference is a null-preserving relabelling. A ``[n_perm, n_subj]`` matrix of
  random ±1 applied to the ``[n_subj, n_feat]`` difference matrix yields the
  whole permuted t-map (fully vectorised). An identity keeps it exact and cheap:
  sign flips never change ``Σ dᵢ²``, so only the mean term moves.
- **unpaired → class-label shuffle** across subjects (each subject is one row,
  so a plain row shuffle respects grouping; a subject with more than one row is
  refused, as the shuffle would split it across the groups). Secondary path.

Two multiplicity-aware p-values come out, both with the ``(1 + b) / (n_perm + 1)``
add-one convention (the observed map counts as one sample, so p is never 0):

- ``p_perm`` — per-feature: how often a feature's own permuted ``|t|`` reaches
  its observed ``|t|``.
- ``p_perm_fwer`` — family-wise: each permutation contributes only its single
  largest ``|t|`` across features to the null (the ``max_abs_t`` null). Testing
  against that controls the chance of *any* false positive, so
  ``p_perm_fwer >= p_perm`` always.

**NaN statistics.** A zero-variance feature (e.g. a connection that sparse rDCM
leaves exactly 0 in every subject) has a NaN observed t. It gets NaN for both
p-values, never the minimum p, and takes no part in the block's family null:
each permutation's maximum is taken over the non-NaN ``|t|`` only, so every
other feature's two p-values are exactly what they would be with the NaN
feature removed from the block. A permutation whose map has no non-NaN ``|t|``
at all contributes 0 to the null (no observed non-zero ``|t|`` is reached by it,
and it stays one of the ``n_perm`` draws), as in
:mod:`bcx_analyze.core.regression`. An infinite ``|t|`` is a real extreme value
and is kept.

Only the ``[n_perm]`` ``max_abs_t`` null is persisted (``permnull_<block>``);
``p_perm`` already carries per-feature significance. Deterministic given ``seed``.

The two building blocks are public so the NBS engine (D17, adapter side) can
consume the *same* null: :func:`observed_t` gives the observed t-map with its
df, and :func:`permuted_t_maps` streams the permuted t-maps in chunks.
:func:`permutation_test` is built on exactly those two, so both consumers see
one sign/label schedule per seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bcx_analyze.core.massuniv import (
    MassUnivariateError,
    detect_design,
    paired_difference_matrix,
    require_some_finite_t,
    welch_df,
)

# Cap the transient permuted-t matrix at this many permutations at a time, so
# memory stays bounded on large feature sets (17k features × 10k perms would be
# > 1 GB in one block). Chunking does not change results: the full sign/label
# schedule is drawn once from the seeded generator, then consumed in slices.
_PERM_CHUNK = 2000


@dataclass
class PermutationResult:
    """Per-feature permutation p-values plus the persisted FWER null."""

    feature_ids: list
    t_obs: np.ndarray           # [n_feat] observed t (matches massuniv)
    p_perm: np.ndarray          # [n_feat] per-feature empirical p
    p_perm_fwer: np.ndarray     # [n_feat] family-wise (max-|t|) p
    max_abs_t_null: np.ndarray  # [n_perm] persisted FWER null
    design: str
    n_permutations: int
    seed: int


def add_one_p(count, n_perm: int):
    """The add-one permutation p ``(1 + count) / (n_perm + 1)`` (the identity row counted once, so never 0).

    ``count`` is how many of the ``n_perm`` permuted statistics reach the observed
    one (scalar or array; each caller keeps its own reach / tie rule). The one copy
    of the formula for the whole package.
    """
    return (1.0 + count) / (n_perm + 1.0)


def permutation_test(
    dataset,
    *,
    n_permutations: int = 10000,
    seed: int = 0,
) -> PermutationResult:
    """Run the subject-grouped permutation test over ``dataset``.

    A feature with a NaN observed t gets NaN ``p_perm`` / ``p_perm_fwer`` and is
    left out of the max-``|t|`` null (module docstring, **NaN statistics**).
    """
    t_obs, _, design = observed_t(dataset)
    require_some_finite_t(t_obs)
    abs_t_obs = np.abs(t_obs)
    nan_obs = np.isnan(t_obs)

    count = np.zeros(t_obs.size, dtype=np.int64)
    abs_t_null = np.empty(n_permutations, dtype=float)
    start = 0
    for t_perm in permuted_t_maps(dataset, n_permutations=n_permutations, seed=seed):
        abs_t = np.abs(t_perm)                                 # [chunk, n_feat]
        count += (abs_t >= abs_t_obs[None, :]).sum(axis=0)
        # A NaN |t| never sets a permutation's maximum (an all-NaN row gives 0).
        filled = np.where(np.isnan(abs_t), 0.0, abs_t)
        abs_t_null[start:start + abs_t.shape[0]] = filled.max(axis=1)
        start += abs_t.shape[0]

    p_perm = add_one_p(count, n_permutations)
    # FWER: #{ max_abs_t_null >= |t_obs| }, via the sorted null (memory-light).
    sorted_null = np.sort(abs_t_null)
    ge = n_permutations - np.searchsorted(sorted_null, abs_t_obs, side="left")
    p_perm_fwer = add_one_p(ge, n_permutations)
    p_perm[nan_obs] = np.nan               # a NaN statistic has no p, never the minimum
    p_perm_fwer[nan_obs] = np.nan

    return PermutationResult(
        feature_ids=list(dataset.feature_ids),
        t_obs=t_obs,
        p_perm=p_perm,
        p_perm_fwer=p_perm_fwer,
        max_abs_t_null=abs_t_null,
        design=design,
        n_permutations=n_permutations,
        seed=seed,
    )


# --- public building blocks (shared with NBS) --------------------------------

def observed_t(dataset) -> tuple[np.ndarray, np.ndarray, str]:
    """Observed t-map: ``(t [n_feat], df [n_feat], design)``.

    Paired → within-subject paired t on ``cond1 − cond0`` with ``df = n_subj − 1``
    (constant across features); unpaired → Welch t with the Welch–Satterthwaite
    df from :func:`bcx_analyze.core.massuniv.welch_df` (varies per feature).
    Matches the ``t``/``df`` columns of :func:`~bcx_analyze.core.massuniv.mass_univariate`.
    Zero-variance features come back NaN; the all-degenerate guard
    (:func:`require_some_finite_t`) is the caller's decision, because NBS must
    run clean on identical inputs (no suprathreshold edge, no component).
    """
    X, y, groups = dataset.X, dataset.y, dataset.groups
    if y is None:
        raise MassUnivariateError("permutation testing requires a labelled y")
    if not np.isfinite(X).all():
        raise MassUnivariateError("X contains non-finite values (see mass_univariate)")
    design = detect_design(groups, y)
    if design == "paired":
        D, _ = paired_difference_matrix(X, groups, y)
        n_subj = D.shape[0]
        _check_paired_n(n_subj)
        t = _paired_t(D, np.ones((1, n_subj)))[0]
        df = np.full(t.size, float(n_subj - 1))
    else:
        _check_one_row_per_subject(groups)
        labels = _unpaired_labels(y)
        X0, X1 = X[labels == 0], X[labels == 1]
        t = _welch_t(X0, X1)
        df = welch_df(X0.var(0, ddof=1), X0.shape[0], X1.var(0, ddof=1), X1.shape[0])
    return t, np.asarray(df, dtype=float), design


def permuted_t_maps(
    dataset,
    *,
    n_permutations: int,
    seed: int,
    chunk: int | None = None,
):
    """Yield permuted t-maps as ``[chunk, n_features]`` arrays (last chunk may be short).

    Paired: sign-flip null via :func:`_paired_t` (a ``[n_perm, n_subj]`` ±1
    schedule drawn once, consumed in slices). Unpaired: Welch t under a
    subject-level label shuffle (one permutation drawn at a time, in order).
    ``chunk`` defaults to the module's ``_PERM_CHUNK`` at call time. Chunking never
    changes values, only memory; the schedule is deterministic given ``seed``.
    """
    chunk = _PERM_CHUNK if chunk is None else int(chunk)
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    X, y, groups = dataset.X, dataset.y, dataset.groups
    if y is None:
        raise MassUnivariateError("permutation testing requires a labelled y")
    if not np.isfinite(X).all():
        raise MassUnivariateError("X contains non-finite values (see mass_univariate)")
    design = detect_design(groups, y)
    rng = np.random.default_rng(seed)

    if design == "paired":
        D, _ = paired_difference_matrix(X, groups, y)
        n_subj = D.shape[0]
        _check_paired_n(n_subj)
        signs = rng.integers(0, 2, size=(n_permutations, n_subj)) * 2 - 1
        for start in range(0, n_permutations, chunk):
            yield _paired_t(D, signs[start:min(start + chunk, n_permutations)])
    else:
        _check_one_row_per_subject(groups)
        labels = _unpaired_labels(y)
        n = labels.size
        for start in range(0, n_permutations, chunk):
            stop = min(start + chunk, n_permutations)
            rows = []
            for _ in range(start, stop):
                lab = labels[rng.permutation(n)]
                rows.append(_welch_t(X[lab == 0], X[lab == 1]))
            yield np.vstack(rows)


# --- paired: within-subject sign flip ---------------------------------------

def _paired_t(D: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Paired t-map for a batch of sign patterns.

    ``D`` is ``[n_subj, n_feat]``; ``signs`` is ``[batch, n_subj]`` of ±1.
    Returns ``[batch, n_feat]``. Uses ``Σ(sᵢdᵢ)² = Σ dᵢ²`` (sign-invariant), so
    only the mean term depends on the signs.
    """
    n = D.shape[0]
    mean = (signs @ D) / n                       # [batch, n_feat]
    ss = (D ** 2).sum(axis=0)                     # [n_feat]
    var = (ss[None, :] - n * mean ** 2) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return mean / np.sqrt(var / n)


def _check_paired_n(n_subj: int) -> None:
    if n_subj < 2:
        raise MassUnivariateError(f"paired permutation needs >= 2 subjects, got {n_subj}")


# --- unpaired: class-label shuffle ------------------------------------------

def _welch_t(X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
    n0, n1 = X0.shape[0], X1.shape[0]
    m0, m1 = X0.mean(0), X1.mean(0)
    v0, v1 = X0.var(0, ddof=1), X1.var(0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (m1 - m0) / np.sqrt(v0 / n0 + v1 / n1)


def _check_one_row_per_subject(groups) -> None:
    """The unpaired path shuffles rows, so each subject must be one row (D11, R115)."""
    if groups is None:
        return
    g = np.asarray(groups)
    _, counts = np.unique(g, return_counts=True)
    repeated = int((counts > 1).sum())
    if repeated:
        raise MassUnivariateError(
            f"the unpaired permutation shuffles rows and needs one row per subject, but "
            f"{repeated} subject(s) have more than one row (a row shuffle would split a subject "
            "across the groups); a paired design needs every subject once in each condition"
        )


def _unpaired_labels(y: np.ndarray) -> np.ndarray:
    """0/1 labels (class 1 = the larger class value), with the per-class size guard."""
    c0, c1 = np.unique(y)
    labels = np.where(y == c1, 1, 0)
    n1 = int(labels.sum())
    if n1 < 2 or (labels.size - n1) < 2:
        raise MassUnivariateError("unpaired permutation needs >= 2 samples per class")
    return labels
