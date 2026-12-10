"""Tests for the subject-grouped permutation engine (core), synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from bcx_analyze.core import MassUnivariateError, add_one_p, mass_univariate, permutation_test


def test_planted_effect_small_p_and_fwer_ge_perm(make_paired):
    ds = make_paired(n_subj=24, n_feat=15, effect_feats=(0, 5), effect=1.2, seed=1)
    res = permutation_test(ds, n_permutations=300, seed=0)

    assert res.design == "paired"
    assert res.max_abs_t_null.shape == (300,)
    # planted features are among the most significant
    assert res.p_perm[0] < 0.05 and res.p_perm[5] < 0.05
    # family-wise correction is never more lenient than per-feature
    assert np.all(res.p_perm_fwer >= res.p_perm - 1e-12)


def test_observed_t_matches_massuniv(make_paired):
    ds = make_paired(n_subj=18, n_feat=12, effect_feats=(2,), effect=0.7, seed=4)
    res = permutation_test(ds, n_permutations=100, seed=0)
    table = mass_univariate(ds)
    np.testing.assert_allclose(res.t_obs, table["t"].to_numpy(), rtol=1e-10)


def test_pure_noise_p_roughly_uniform(make_paired):
    # no planted effect: empirical p should be broadly spread, not all significant
    ds = make_paired(n_subj=20, n_feat=200, effect=0.0, seed=11)
    res = permutation_test(ds, n_permutations=500, seed=0)
    assert 0.35 < res.p_perm.mean() < 0.65
    # false-positive rate near the nominal level
    assert (res.p_perm < 0.05).mean() < 0.15


def test_determinism_under_seed(make_paired):
    ds = make_paired(n_subj=16, n_feat=10, effect_feats=(1,), effect=1.0, seed=2)
    a = permutation_test(ds, n_permutations=200, seed=42)
    b = permutation_test(ds, n_permutations=200, seed=42)
    np.testing.assert_array_equal(a.p_perm, b.p_perm)
    np.testing.assert_array_equal(a.max_abs_t_null, b.max_abs_t_null)
    # a different seed gives a different null
    c = permutation_test(ds, n_permutations=200, seed=7)
    assert not np.array_equal(a.max_abs_t_null, c.max_abs_t_null)


def test_chunking_invariant(make_paired, monkeypatch):
    # chunked vs single-block permutation give identical results (same seed schedule)
    ds = make_paired(n_subj=22, n_feat=30, effect_feats=(4,), effect=0.8, seed=6)
    import bcx_analyze.core.permutation as perm
    full = permutation_test(ds, n_permutations=250, seed=3)
    monkeypatch.setattr(perm, "_PERM_CHUNK", 32)
    chunked = permutation_test(ds, n_permutations=250, seed=3)
    np.testing.assert_array_equal(full.max_abs_t_null, chunked.max_abs_t_null)
    np.testing.assert_array_equal(full.p_perm, chunked.p_perm)


def test_unpaired_permutation_runs(make_unpaired):
    ds = make_unpaired(n0=12, n1=14, n_feat=10, effect_feats=(3,), effect=1.6, seed=5)
    res = permutation_test(ds, n_permutations=300, seed=0)
    assert res.design == "unpaired"
    assert res.max_abs_t_null.shape == (300,)
    assert res.p_perm[3] < 0.05
    assert np.all(res.p_perm_fwer >= res.p_perm - 1e-12)


def test_identical_conditions_raise(dataset_factory):
    # Direct callers get the same all-non-finite guard as mass_univariate.
    rng = np.random.default_rng(5)
    n_subj, n_feat = 8, 5
    base = rng.standard_normal((n_subj, n_feat))
    subs = [f"S{i:03d}" for i in range(n_subj)]
    ds = dataset_factory(np.vstack([base, base]), [0] * n_subj + [1] * n_subj, subs + subs)
    with pytest.raises(MassUnivariateError, match="non-finite"):
        permutation_test(ds, n_permutations=20, seed=0)


# --- public building blocks (shared with NBS) --------------------------------

def test_permuted_t_maps_paired_chunks_and_observed_t(make_paired):
    from bcx_analyze.core.permutation import observed_t, permuted_t_maps

    ds = make_paired(n_subj=14, n_feat=12, effect_feats=(1,), effect=0.9, seed=8)
    chunks = list(permuted_t_maps(ds, n_permutations=45, seed=0, chunk=20))
    assert [c.shape for c in chunks] == [(20, 12), (20, 12), (5, 12)]

    t, df, design = observed_t(ds)
    assert design == "paired" and df.shape == (12,) and (df == 13.0).all()
    np.testing.assert_allclose(t, mass_univariate(ds)["t"].to_numpy(), rtol=1e-10)


def test_permuted_t_maps_reproducible_and_chunk_invariant(make_paired, make_unpaired):
    from bcx_analyze.core.permutation import permuted_t_maps

    for ds in (make_paired(n_subj=12, n_feat=8, seed=9),
               make_unpaired(n0=8, n1=9, n_feat=8, effect_feats=(0,), effect=1.0, seed=9)):
        a = np.vstack(list(permuted_t_maps(ds, n_permutations=33, seed=5, chunk=10)))
        a2 = np.vstack(list(permuted_t_maps(ds, n_permutations=33, seed=5, chunk=10)))
        b = np.vstack(list(permuted_t_maps(ds, n_permutations=33, seed=5)))
        c = np.vstack(list(permuted_t_maps(ds, n_permutations=33, seed=6)))
        assert a.shape == (33, 8)
        np.testing.assert_array_equal(a, a2)                  # same seed, same chunk: exact
        np.testing.assert_allclose(a, b, rtol=1e-12)          # chunking: BLAS last-bit only
        assert not np.allclose(a, c)


def test_observed_t_unpaired_welch_df_matches_mass_univariate(make_unpaired):
    from bcx_analyze.core.permutation import observed_t

    ds = make_unpaired(n0=9, n1=12, n_feat=6, effect_feats=(2,), effect=1.2, seed=3)
    t, df, design = observed_t(ds)
    table = mass_univariate(ds)
    assert design == "unpaired"
    np.testing.assert_allclose(t, table["t"].to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(df, table["df"].to_numpy(), rtol=1e-10)


def test_add_one_p_scalar_array_never_zero_identity_counted_once(make_paired):
    # the identity row counts once: no permuted value reaching the observed gives 1/(n+1), never 0
    assert add_one_p(0, 99) == 1.0 / 100.0
    assert add_one_p(99, 99) == 1.0                       # every permutation reaches: p = 1
    assert add_one_p(0, 0) == 1.0                         # no permutations: only the identity
    assert isinstance(add_one_p(3, 9), float)
    counts = np.array([0, 1, 4, 9])
    p = add_one_p(counts, 9)
    np.testing.assert_array_equal(p, (1.0 + counts) / 10.0)
    assert p.dtype == np.float64 and np.all(p > 0) and np.all(p <= 1.0)
    # a planted effect far beyond the null still gets p = 1/(n+1) from the engine, not 0
    ds = make_paired(n_subj=20, n_feat=4, effect_feats=(0,), effect=5.0, seed=3)
    res = permutation_test(ds, n_permutations=50, seed=0)
    assert res.p_perm[0] == add_one_p(0, 50) and res.p_perm_fwer[0] == add_one_p(0, 50)


# --- NaN statistics (a zero-variance feature) ---------------------------------------------------

def _with_constant_column(ds, dataset_factory, at: int):
    """``ds`` with one constant column inserted at index ``at`` (zero variance → NaN t)."""
    X = np.insert(ds.X, at, 0.25, axis=1)
    return dataset_factory(X, ds.y, ds.groups)


@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_constant_feature_gets_nan_p_and_leaves_the_block_unchanged(
        design, make_paired, make_unpaired, dataset_factory):
    # A constant feature has a NaN observed t. It must get NaN p (never the minimum p) and must
    # not reach the max-|t| null: every other feature's p_perm and p_perm_fwer, and the null
    # itself, are exactly those of the block without it. The schedule depends on the subjects
    # only, so both runs see the same sign flips / label shuffles.
    if design == "paired":
        base = make_paired(n_subj=20, n_feat=6, effect_feats=(1,), effect=1.5, seed=21)
    else:
        base = make_unpaired(n0=12, n1=13, n_feat=6, effect_feats=(1,), effect=1.8, seed=21)
    at = 3
    with_const = _with_constant_column(base, dataset_factory, at)

    ref = permutation_test(base, n_permutations=400, seed=5)
    res = permutation_test(with_const, n_permutations=400, seed=5)
    assert res.design == design
    assert np.isnan(res.t_obs[at])
    assert np.isnan(res.p_perm[at]) and np.isnan(res.p_perm_fwer[at])
    keep = np.arange(with_const.n_features) != at
    np.testing.assert_array_equal(res.p_perm[keep], ref.p_perm)
    np.testing.assert_array_equal(res.p_perm_fwer[keep], ref.p_perm_fwer)
    np.testing.assert_array_equal(res.max_abs_t_null, ref.max_abs_t_null)
    assert np.isfinite(res.max_abs_t_null).all()
    # the planted effect (index 1 in both) stays significant family-wise
    assert np.isfinite(res.p_perm_fwer[1]) and res.p_perm_fwer[1] < 0.05


def test_null_row_without_a_finite_t_contributes_zero(dataset_factory):
    # Feature 0: a single nonzero paired difference (|t| = 1 on every non-trivial sign pattern);
    # feature 1: constant (NaN throughout). Every null row's max is 1.0 — the NaN column never
    # sets or poisons it — and the constant feature's p is NaN.
    n = 6
    subs = [f"S{i}" for i in range(n)]
    cond0 = np.zeros((n, 2))
    cond1 = np.zeros((n, 2))
    cond1[0, 0] = 1.0
    ds = dataset_factory(np.vstack([cond0, cond1]), [0] * n + [1] * n, subs + subs)
    res = permutation_test(ds, n_permutations=64, seed=0)
    assert np.isnan(res.p_perm[1]) and np.isnan(res.p_perm_fwer[1])
    assert np.isfinite(res.max_abs_t_null).all()
    np.testing.assert_allclose(res.max_abs_t_null, 1.0)
    assert res.p_perm_fwer[0] == 1.0                    # every null row reaches |t| = 1
