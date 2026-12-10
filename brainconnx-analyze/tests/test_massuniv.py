"""Tests for the mass-univariate two-group test (core), synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bcx_analyze.core import (
    benjamini_hochberg,
    detect_design,
    mass_univariate,
    paired_class_arrays,
)
from bcx_analyze.core.massuniv import MassUnivariateError

EXPECTED_COLS = [
    "n_used", "mean_diff", "mean_diff_ci_low", "mean_diff_ci_high",
    "t", "df", "cohens_d", "p_unc", "p_fdr",
]


def test_detect_design_paired_and_unpaired(make_paired, make_unpaired):
    assert detect_design(*_gy(make_paired())) == "paired"
    assert detect_design(*_gy(make_unpaired())) == "unpaired"


def _gy(ds):
    return ds.groups, ds.y


def test_paired_t_matches_scipy(make_paired):
    ds = make_paired(n_subj=20, n_feat=12, effect_feats=(1, 4), effect=0.8, seed=1)
    table = mass_univariate(ds)

    A0, A1, _ = paired_class_arrays(ds.X, ds.groups, ds.y)
    t_ref, p_ref = stats.ttest_rel(A1, A0, axis=0)
    np.testing.assert_allclose(table["t"].to_numpy(), t_ref, rtol=1e-10)
    np.testing.assert_allclose(table["p_unc"].to_numpy(), p_ref, rtol=1e-10)
    # mean_diff is cond1 - cond0
    np.testing.assert_allclose(table["mean_diff"].to_numpy(), (A1 - A0).mean(0), rtol=1e-10)
    # paired Cohen's d = mean(diff) / sd(diff)
    d_ref = (A1 - A0).mean(0) / (A1 - A0).std(0, ddof=1)
    np.testing.assert_allclose(table["cohens_d"].to_numpy(), d_ref, rtol=1e-10)


def test_planted_effect_surfaces(make_paired):
    effect_feats = (2, 7)
    ds = make_paired(n_subj=30, n_feat=20, effect_feats=effect_feats, effect=1.0, seed=3)
    table = mass_univariate(ds)
    planted = table.iloc[list(effect_feats)]
    others = table.drop(table.index[list(effect_feats)])
    assert (planted["p_unc"] < 1e-3).all()
    assert (planted["p_fdr"] < 0.05).all()
    # null features are mostly non-significant
    assert (others["p_fdr"] < 0.05).mean() < 0.2


def test_ci_brackets_mean_diff(make_paired):
    ds = make_paired(n_subj=25, n_feat=10, effect_feats=(0,), effect=1.2, seed=5)
    table = mass_univariate(ds)
    assert (table["mean_diff_ci_low"] <= table["mean_diff"]).all()
    assert (table["mean_diff"] <= table["mean_diff_ci_high"]).all()


def test_bh_monotone_and_ge_unc(make_paired):
    ds = make_paired(n_subj=20, n_feat=40, effect_feats=(1, 2, 3), effect=0.9, seed=7)
    table = mass_univariate(ds)
    assert (table["p_fdr"] >= table["p_unc"] - 1e-12).all()
    assert (table["p_fdr"] <= 1.0 + 1e-12).all()
    # sorted by p_unc, p_fdr is non-decreasing
    ordered = table.sort_values("p_unc")
    assert np.all(np.diff(ordered["p_fdr"].to_numpy()) >= -1e-12)


def test_bh_reference_small():
    # Hand-checked: p = [.01,.02,.03,.04,.05], n=5
    # scaled = p*5/rank = [.05,.05,.05,.05,.05]; cummin-from-top = .05 all.
    p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    np.testing.assert_allclose(benjamini_hochberg(p), np.full(5, 0.05))
    # unsorted input handled by position
    p2 = np.array([0.04, 0.01, 0.05, 0.02, 0.03])
    np.testing.assert_allclose(benjamini_hochberg(p2), np.full(5, 0.05))


def test_bh_nan_is_not_a_test(make_paired, dataset_factory):
    # A NaN p (zero-variance feature) stays NaN and is not counted in m: the other features'
    # adjusted p are exactly those of the block without it.
    p = np.array([0.01, np.nan, 0.04, 0.03, np.nan, 0.02])
    q = benjamini_hochberg(p)
    assert np.isnan(q[[1, 4]]).all()
    np.testing.assert_array_equal(q[[0, 2, 3, 5]], benjamini_hochberg(p[[0, 2, 3, 5]]))
    np.testing.assert_allclose(q[[0, 2, 3, 5]], np.full(4, 0.04))
    assert np.isnan(benjamini_hochberg(np.array([np.nan, np.nan]))).all()
    # the same through mass_univariate: a constant column leaves every other p_fdr unchanged
    ds = make_paired(n_subj=16, n_feat=8, effect_feats=(2,), effect=1.0, seed=4)
    table = mass_univariate(ds)
    with_const = mass_univariate(dataset_factory(np.insert(ds.X, 5, 1.0, axis=1), ds.y, ds.groups))
    assert np.isnan(with_const["p_unc"].iloc[5]) and np.isnan(with_const["p_fdr"].iloc[5])
    np.testing.assert_array_equal(with_const["p_fdr"].drop(index="f005").to_numpy()[:5],
                                  table["p_fdr"].to_numpy()[:5])


def test_index_and_columns(make_paired):
    ds = make_paired(n_subj=12, n_feat=6, seed=9)
    table = mass_univariate(ds)
    assert list(table.columns) == EXPECTED_COLS
    assert list(table.index) == ds.feature_ids
    assert (table["n_used"] == 12).all()
    assert (table["df"] == 11).all()


def test_unpaired_welch_runs_and_matches(make_unpaired):
    ds = make_unpaired(n0=14, n1=16, n_feat=8, effect_feats=(3,), effect=1.5, seed=2)
    assert detect_design(ds.groups, ds.y) == "unpaired"
    table = mass_univariate(ds)
    X0, X1 = ds.X[ds.y == 0], ds.X[ds.y == 1]
    t_ref, p_ref = stats.ttest_ind(X1, X0, axis=0, equal_var=False)
    np.testing.assert_allclose(table["t"].to_numpy(), t_ref, rtol=1e-10)
    np.testing.assert_allclose(table["p_unc"].to_numpy(), p_ref, rtol=1e-10)
    assert (table["n_used"] == 30).all()
    assert table.loc[table.index[3], "p_fdr"] < 0.05


def test_non_finite_X_raises(make_paired):
    ds = make_paired(n_subj=8, n_feat=5, seed=0)
    ds.X[0, 0] = np.nan
    with pytest.raises(MassUnivariateError, match="non-finite"):
        mass_univariate(ds)


# --- all-non-finite guard (identical inputs must fail loudly) ----------------

def test_paired_identical_conditions_raise(dataset_factory):
    # Same rows for both classes: every within-pair difference is exactly zero,
    # so every t is NaN. This is the "same folder loaded twice" failure mode.
    rng = np.random.default_rng(11)
    n_subj, n_feat = 10, 6
    base = rng.standard_normal((n_subj, n_feat))
    subs = [f"S{i:03d}" for i in range(n_subj)]
    ds = dataset_factory(
        np.vstack([base, base]),
        [0] * n_subj + [1] * n_subj,
        subs + subs,
    )
    assert detect_design(ds.groups, ds.y) == "paired"
    with pytest.raises(MassUnivariateError, match="non-finite"):
        mass_univariate(ds)


@pytest.mark.filterwarnings("ignore:Precision loss occurred:RuntimeWarning")
@pytest.mark.parametrize("rows", ["noisy", "constant"])
def test_unpaired_identical_groups_raise(rows, dataset_factory):
    # Disjoint subjects but byte-identical class blocks. With noisy rows the
    # Welch t is exactly 0 everywhere (finite, so not "non-finite" — but just
    # as degenerate); with constant rows SciPy returns a NaN/0 mix. Both must
    # trip the guard.
    rng = np.random.default_rng(12)
    n, n_feat = 9, 6
    block = rng.standard_normal((n, n_feat))
    if rows == "constant":
        block = np.tile(block[0], (n, 1))
    ds = dataset_factory(
        np.vstack([block, block]),
        [0] * n + [1] * n,
        [f"A{i:03d}" for i in range(n)] + [f"B{i:03d}" for i in range(n)],
    )
    assert detect_design(ds.groups, ds.y) == "unpaired"
    with pytest.raises(MassUnivariateError, match="non-finite"):
        mass_univariate(ds)


@pytest.mark.filterwarnings("ignore:Precision loss occurred:RuntimeWarning")
@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_single_constant_feature_passes_through(design, make_paired, make_unpaired):
    # One zero-variance feature is legitimate: it yields a lone NaN t and must
    # not trip the all-non-finite guard. Every other feature stays finite.
    ds = make_paired(n_subj=12, n_feat=7, seed=4) if design == "paired" \
        else make_unpaired(n0=10, n1=12, n_feat=7, seed=4)
    const = 3
    ds.X[:, const] = 0.5

    table = mass_univariate(ds)

    is_nan = table["t"].isna().to_numpy()
    expected = np.zeros(ds.n_features, dtype=bool)
    expected[const] = True
    np.testing.assert_array_equal(is_nan, expected)
    assert np.isfinite(table["p_unc"].to_numpy()[~expected]).all()
    # BH leaves the NaN p out (not a test): NaN p_fdr there, finite everywhere else
    np.testing.assert_array_equal(table["p_fdr"].isna().to_numpy(), expected)
    assert list(table.columns) == EXPECTED_COLS
