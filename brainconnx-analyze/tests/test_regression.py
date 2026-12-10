"""Tests for the in-sample regression core: full-model OLS + Freedman–Lane permutation (``core.regression``)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bcx_analyze.core.massuniv import benjamini_hochberg
from bcx_analyze.core.regression import (
    SCHEMES,
    FamilyMember,
    RegressionError,
    check_schedule,
    draw_schedule,
    family_correction,
    max_t_p,
    ols_fit,
    permutation_regression,
    permuted_t_maps,
    schedule_fingerprint,
)


def _data(seed=0, n=30, P=6, k=3, effect=0.3, conf_x=1.0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, k))
    x = conf_x * Z[:, 0] + rng.standard_normal(n)
    X = Z @ rng.standard_normal((k, P)) + effect * x[:, None] + rng.standard_normal((n, P))
    return X, x, Z


def _refit(X, x, Z):
    """Per-feature lstsq on [1, x, Z] — the slow reference: (b, se, t)."""
    n = X.shape[0]
    D = np.column_stack([np.ones(n), x] + ([Z] if Z is not None else []))
    beta, *_ = np.linalg.lstsq(D, X, rcond=None)
    resid = X - D @ beta
    df = n - D.shape[1]
    se = np.sqrt((resid ** 2).sum(0) / df * np.linalg.inv(D.T @ D)[1, 1])
    return beta[1], se, beta[1] / se


def _naive_perm_t(X, x, Z, schedule, scheme):
    """Refit the full model per permutation, from scratch (FL: X* = F + R[π])."""
    n = X.shape[0]
    A = np.column_stack([np.ones(n), Z])
    F = A @ np.linalg.lstsq(A, X, rcond=None)[0]
    R = X - F
    out = []
    for p in schedule:
        if scheme == "freedman_lane":
            out.append(_refit(F + R[p], x, Z)[2])
        elif scheme == "manly":
            out.append(_refit(X[p], x, Z)[2])
        else:
            out.append(_refit(X, x[p], Z)[2])
    return np.array(out)


# --- the observed fit ------------------------------------------------------------------------

def test_fit_matches_per_feature_lstsq_and_partial_correlation():
    X, x, Z = _data()
    fit = ols_fit(X, x, Z)
    b, se, t = _refit(X, x, Z)
    df = 30 - 2 - 3
    assert fit.df == df and fit.n == 30 and fit.n_confounds == 3
    np.testing.assert_allclose(fit.b, b, rtol=1e-10)
    np.testing.assert_allclose(fit.se, se, rtol=1e-10)
    np.testing.assert_allclose(fit.t, t, rtol=1e-10)
    np.testing.assert_allclose(fit.p_unc, 2 * stats.t.sf(np.abs(t), df), rtol=1e-9)
    # partial r = corr(M_Z x, M_Z X_j) = t / sqrt(t² + df)
    A = np.column_stack([np.ones(30), Z])
    M = np.eye(30) - A @ np.linalg.pinv(A)
    xr, Xr = M @ x, M @ X
    pr = [np.corrcoef(xr, Xr[:, j])[0, 1] for j in range(X.shape[1])]
    np.testing.assert_allclose(fit.partial_r, pr, rtol=1e-9)
    np.testing.assert_allclose(fit.partial_r, t / np.sqrt(t ** 2 + df), rtol=1e-12)


def test_no_confounds_matches_pearson_and_linregress():
    X, x, _ = _data(k=1)
    fit = ols_fit(X, x)
    assert fit.df == 30 - 2
    for j in range(X.shape[1]):
        lr = stats.linregress(x, X[:, j])
        assert fit.b[j] == pytest.approx(lr.slope, rel=1e-10)
        assert fit.se[j] == pytest.approx(lr.stderr, rel=1e-9)
        assert fit.p_unc[j] == pytest.approx(lr.pvalue, rel=1e-8)
        assert fit.partial_r[j] == pytest.approx(stats.pearsonr(x, X[:, j])[0], rel=1e-10)


def test_full_model_is_not_the_residualise_x_shortcut():
    """With the outcome correlated with a confound, residualising X on Z and testing the raw
    outcome shrinks b by var(x|z)/var(x); the full model recovers the planted slope."""
    rng = np.random.default_rng(3)
    n, P = 4000, 20
    z = rng.standard_normal(n)
    x = 0.6 * z + 0.8 * rng.standard_normal(n)              # var(x) = 1, var(x | z) = 0.64
    X = 0.5 * x[:, None] + 1.0 * z[:, None] + rng.standard_normal((n, P))
    fit = ols_fit(X, x, z[:, None])
    assert np.mean(fit.b) == pytest.approx(0.5, abs=0.02)
    A = np.column_stack([np.ones(n), z])
    Xr = X - A @ np.linalg.lstsq(A, X, rcond=None)[0]       # the 2-group runners' pre-test shortcut
    b_shortcut = np.array([stats.linregress(x, Xr[:, j]).slope for j in range(P)])
    assert np.mean(b_shortcut) == pytest.approx(0.5 * 0.64, abs=0.02)
    # and the true partial r: 0.5·0.8 / sqrt(0.25·0.64 + 1)
    assert np.mean(fit.partial_r) == pytest.approx(0.4 / np.sqrt(1.16), abs=0.01)


def test_rank_deficient_design_is_a_clear_error():
    X, x, Z = _data()
    Zc = Z.copy()
    Zc[:, 1] = 7.0
    with pytest.raises(RegressionError, match=r"rank-deficient.*constant column\(s\) \['sex'\]"):
        ols_fit(X, x, Zc, z_names=["age", "sex", "delay"])
    Zd = np.column_stack([Z, Z[:, 0] * 2])
    with pytest.raises(RegressionError, match="linearly dependent"):
        ols_fit(X, x, Zd)
    with pytest.raises(RegressionError, match="constant column.*'severity'"):
        ols_fit(X, np.full(30, 3.0), Z, x_name="severity")
    with pytest.raises(RegressionError, match="df = n − 2 − k"):
        ols_fit(X[:5], x[:5], Z[:5])


def test_degenerate_feature_is_one_nan_never_a_crash():
    X, x, Z = _data()
    X[:, 2] = 4.2                                    # constant
    X[:, 4] = 3 * Z[:, 1] - 1                        # entirely inside span[1, Z]
    res = permutation_regression(X, x, Z, n_permutations=99, seed=0)
    for col in ("b", "t", "partial_r", "p_unc", "p_perm", "p_perm_fwer", "p_fdr", "p_perm_fdr"):
        v = getattr(res, col)
        assert np.isnan(v[[2, 4]]).all() and np.isfinite(np.delete(v, [2, 4])).all(), col
    assert res.degenerate.tolist() == [False, False, True, False, True, False]
    assert np.isfinite(res.max_abs_t_null).all()
    with pytest.raises(RegressionError, match="every one"):
        ols_fit(np.ones((30, 3)), x, Z)
    Xn = X.copy()
    Xn[0, 0] = np.nan
    with pytest.raises(RegressionError, match="non-finite"):
        ols_fit(Xn, x, Z)
    with pytest.raises(RegressionError, match="non-finite"):
        ols_fit(X, np.where(np.arange(30) == 0, np.nan, x), Z)


def test_repeated_subjects_refused():
    X, x, Z = _data()
    groups = [f"S{i}" for i in range(29)] + ["S0"]
    with pytest.raises(RegressionError, match="out of scope"):
        permutation_regression(X, x, Z, n_permutations=9, groups=groups)


# --- permutations -------------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("chunk", [1, 7, None])
def test_fast_path_equals_naive_refit(scheme, chunk):
    X, x, Z = _data(seed=5)
    X[:, 3] = 2.0                                    # a degenerate column rides along as NaN
    schedule = draw_schedule(30, 40, seed=11)
    fast = np.vstack(list(permuted_t_maps(X, x, Z, schedule=schedule, scheme=scheme, chunk=chunk)))
    naive = _naive_perm_t(X, x, Z, schedule, scheme)
    assert np.isnan(fast[:, 3]).all()
    keep = [0, 1, 2, 4, 5]
    np.testing.assert_allclose(fast[:, keep], naive[:, keep], rtol=1e-9, atol=1e-11)


def test_add_one_p_fwer_ge_perm_and_bh():
    X, x, Z = _data(effect=1.0)
    res = permutation_regression(X, x, Z, n_permutations=199, seed=1)
    assert (res.p_perm >= 1 / 200).all() and (res.p_perm_fwer >= 1 / 200).all()
    assert (res.p_perm_fwer >= res.p_perm - 1e-15).all()
    np.testing.assert_allclose(res.p_perm_fdr, benjamini_hochberg(res.p_perm))
    np.testing.assert_allclose(res.p_fdr, benjamini_hochberg(res.p_unc))
    assert res.max_abs_t_null.shape == (199,) and res.n_permutations == 199
    # p_perm is the add-one count against the streamed maps
    t = np.vstack(list(permuted_t_maps(X, x, Z, schedule=draw_schedule(30, 199, 1))))
    count = (np.abs(t) >= np.abs(res.t) * (1 - 1e-10)).sum(0)
    np.testing.assert_allclose(res.p_perm, (1 + count) / 200)
    np.testing.assert_allclose(res.max_abs_t_null, np.abs(t).max(1))
    # the identity permutation reaches the observed |t| (ties count)
    ident = np.tile(np.arange(30), (1, 1))
    one = permutation_regression(X, x, Z, schedule=ident)
    np.testing.assert_allclose(one.p_perm, 1.0)


def test_determinism_and_supplied_schedule():
    X, x, Z = _data()
    a = permutation_regression(X, x, Z, n_permutations=60, seed=7)
    b = permutation_regression(X, x, Z, n_permutations=60, seed=7)
    c = permutation_regression(X, x, Z, n_permutations=60, seed=8)
    np.testing.assert_array_equal(a.p_perm, b.p_perm)
    np.testing.assert_array_equal(a.max_abs_t_null, b.max_abs_t_null)
    assert a.schedule_hash == b.schedule_hash != c.schedule_hash
    sched = draw_schedule(30, 60, 7)
    d = permutation_regression(X, x, Z, schedule=sched, n_permutations=5, seed=99)   # schedule wins
    np.testing.assert_array_equal(d.max_abs_t_null, a.max_abs_t_null)
    assert d.seed is None and a.seed == 7 and d.schedule_hash == schedule_fingerprint(sched)
    e = permutation_regression(X, x, Z, n_permutations=60, seed=7, chunk=3)
    np.testing.assert_allclose(e.max_abs_t_null, a.max_abs_t_null, rtol=1e-12)


def test_schedule_validation():
    s = draw_schedule(10, 5, 0)
    assert s.shape == (5, 10) and (np.sort(s, 1) == np.arange(10)).all()
    with pytest.raises(RegressionError, match="shape"):
        check_schedule(s, 11)
    bad = s.copy()
    bad[2, 0] = bad[2, 1]
    with pytest.raises(RegressionError, match="row 2"):
        check_schedule(bad, 10)
    with pytest.raises(RegressionError, match="at least one"):
        X, x, Z = _data()
        permutation_regression(X, x, Z, n_permutations=0)


def test_subset_nulls_are_maxima_over_the_subset():
    X, x, Z = _data(P=8)
    res = permutation_regression(X, x, Z, n_permutations=50, seed=2, subsets={"a": [1, 5], "b": [7]})
    t = np.abs(np.vstack(list(permuted_t_maps(X, x, Z, schedule=draw_schedule(30, 50, 2)))))
    np.testing.assert_allclose(res.subset_max_null["a"], t[:, [1, 5]].max(1))
    np.testing.assert_allclose(res.subset_max_null["b"], t[:, 7])
    with pytest.raises(RegressionError, match="outside"):
        permutation_regression(X, x, Z, n_permutations=5, subsets={"c": [8]})


# --- calibration + power --------------------------------------------------------------------------

def _null_sim(rng, n=40, P=5):
    """Null data: a skewed confound drives BOTH the outcome and the features; skewed errors."""
    z1 = rng.exponential(1.0, n) - 1.0
    z2 = rng.standard_normal(n)
    x = 0.8 * z1 + 0.6 * rng.exponential(1.0, n)
    X = 1.5 * z1[:, None] + 0.5 * z2[:, None] + (rng.exponential(1.0, (n, P)) - 1.0)
    return X, x, np.column_stack([z1, z2])


def test_freedman_lane_null_calibration_under_a_strong_skewed_confound():
    rng = np.random.default_rng(20261002)
    n_sim, P, n_perm, alpha = 400, 5, 199, 0.05
    rej = fwer = 0
    for i in range(n_sim):
        X, x, Z = _null_sim(rng, P=P)
        res = permutation_regression(X, x, Z, n_permutations=n_perm, seed=i)
        rej += int((res.p_perm <= alpha).sum())
        fwer += int((res.p_perm_fwer <= alpha).any())
    # 4-SD binomial bounds around the nominal 0.05 (exact for 199 perms: 10/200)
    for rate, m in ((rej / (n_sim * P), n_sim * P), (fwer / n_sim, n_sim)):
        sd = np.sqrt(alpha * (1 - alpha) / m)
        assert abs(rate - alpha) < 4 * sd, (rate, m)


def test_planted_effect_recovered_with_sign_and_size():
    rng = np.random.default_rng(4)
    n, P = 400, 10
    z = rng.standard_normal(n)
    x = 0.6 * z + 0.8 * rng.standard_normal(n)
    X = 1.0 * z[:, None] + rng.standard_normal((n, P))
    X[:, 0] += 0.5 * x                                       # planted, true partial r = 0.371
    X[:, 1] -= 0.5 * x                                       # planted, negative
    res = permutation_regression(X, x, z[:, None], n_permutations=499, seed=0)
    true_r = 0.4 / np.sqrt(1.16)
    assert res.partial_r[0] == pytest.approx(true_r, abs=0.13)
    assert res.partial_r[1] == pytest.approx(-true_r, abs=0.13)
    assert res.p_perm_fwer[0] < 0.01 and res.p_perm_fwer[1] < 0.01
    assert res.b[0] == pytest.approx(0.5, abs=0.15) and res.b[1] == pytest.approx(-0.5, abs=0.15)
    assert (res.p_perm_fdr[2:] > 0.05).sum() >= 7


# --- families ---------------------------------------------------------------------------------------

def test_family_correction_on_one_schedule():
    X, x, Z = _data(P=6, effect=0.6)
    Xa, Xb = X[:, :4], X[:, 4:]
    sched = draw_schedule(30, 199, 3)
    ra = permutation_regression(Xa, x, Z, schedule=sched, subsets={"fam": [0, 1, 2, 3]})
    rb = permutation_regression(Xb, x, Z, schedule=sched, subsets={"fam": [0, 1]})
    fam = family_correction([
        FamilyMember("a", ra.t, ra.p_perm, ra.subset_max_null["fam"], ra.schedule_hash),
        FamilyMember("b", rb.t, rb.p_perm, rb.subset_max_null["fam"], rb.schedule_hash),
    ])
    # the family = both whole blocks → its null is the max of the block nulls; FWER ≥ per block
    np.testing.assert_allclose(fam.max_abs_t_null, np.maximum(ra.max_abs_t_null, rb.max_abs_t_null))
    assert (fam.p_perm_fwer[0] >= ra.p_perm_fwer - 1e-15).all()
    assert (fam.p_perm_fwer[1] >= rb.p_perm_fwer - 1e-15).all()
    # and it equals the max-T of one run over all six columns on the same schedule
    whole = permutation_regression(X, x, Z, schedule=sched)
    np.testing.assert_allclose(np.concatenate(fam.p_perm_fwer), whole.p_perm_fwer)
    # BH over the family = a hand BH over the concatenated p_perm
    p = np.concatenate([ra.p_perm, rb.p_perm])
    order = np.argsort(p)
    hand = np.empty(6)
    adj = np.minimum.accumulate((p[order] * 6 / np.arange(1, 7))[::-1])[::-1]
    hand[order] = np.minimum(adj, 1)
    np.testing.assert_allclose(np.concatenate(fam.p_perm_fdr), hand)
    assert fam.n_tests == 6


def test_family_refuses_different_schedules():
    X, x, Z = _data()
    ra = permutation_regression(X, x, Z, n_permutations=20, seed=1)
    rb = permutation_regression(X, x, Z, n_permutations=20, seed=2)
    with pytest.raises(RegressionError, match="different schedules"):
        family_correction([FamilyMember("a", ra.t, ra.p_perm, ra.max_abs_t_null, ra.schedule_hash),
                           FamilyMember("b", rb.t, rb.p_perm, rb.max_abs_t_null, rb.schedule_hash)])
    with pytest.raises(RegressionError, match="at least one"):
        family_correction([])


def test_max_t_p_nan_and_add_one():
    p = max_t_p(np.array([0.5, np.nan, 10.0]), np.array([1.0, 2.0, 3.0]))
    assert p[0] == pytest.approx(4 / 4) and np.isnan(p[1]) and p[2] == pytest.approx(1 / 4)
