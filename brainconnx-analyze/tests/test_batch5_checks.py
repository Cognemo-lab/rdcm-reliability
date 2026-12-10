"""Triage batch 5 (review rows R120-R132): screening criteria, class sizes, CV-ridge memory, families, clustering."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    ClassificationSettings,
    CVRegressionSettings,
    TuningSettings,
    load_roi_set,
    run_classification,
    run_classification_tuning,
    run_clustering,
)
from bcx_analyze.connectivity.cluster_run import CLUSTER_ORDER
from bcx_analyze.core import cvregress
from bcx_analyze.core.clustering import ClusteringError, kmeans_fit
from bcx_analyze.core.cv import ClassBalanceWarning, check_class_subjects
from bcx_analyze.core.cvregress import CVRegressionError, CVRidgeConfig, cv_ridge
from bcx_analyze.core.infold import FoldContext, InFoldError, ReliabilityFilter
from bcx_analyze.core.reliability import ML_CRITERIA, check_ml_criterion, reliability_per_feature
from test_cluster_run import INPUTS, _table
from test_cvregress import _ds, _signal
from test_massuniv_run import CONN, LABEL, _paired_bundles, _write_bundle
from test_regress_features import _derived_twin, _run_features, _settings
from test_regress_run import _cohort


# --- R128: the sem_rel criterion -------------------------------------------------------------------

def _prior_collapsed_stack(n=20, seed=0):
    """Feature 0: large (~1.0) and stable in relative terms (halves differ by ~0.05, 5 %).
    Feature 1: prior-collapsed, both halves near 0 (~0.01) and differing by ~0.005 (50 %).

    Raw SEM favours feature 1 (smaller absolute differences); relative SEM favours feature 0.
    """
    rng = np.random.default_rng(seed)
    big = 1.0 + 0.2 * rng.standard_normal(n)
    small = 0.01 + 0.002 * rng.standard_normal(n)
    h1 = np.column_stack([big + 0.025 * rng.standard_normal(n), small + 0.0025 * rng.standard_normal(n)])
    h2 = np.column_stack([big + 0.025 * rng.standard_normal(n), small + 0.0025 * rng.standard_normal(n)])
    return h1, h2


def test_sem_rel_is_sem_over_mean_magnitude_and_sem_is_unchanged():
    h1, h2 = _prior_collapsed_stack()
    sem = reliability_per_feature(h1, h2, "sem")
    np.testing.assert_array_equal(sem, np.mean(np.abs(h1 - h2), axis=0) / np.sqrt(2.0))   # the base formula
    rel = reliability_per_feature(h1, h2, "sem_rel")
    np.testing.assert_allclose(rel, sem / np.mean((np.abs(h1) + np.abs(h2)) / 2, axis=0))
    assert sem[1] < sem[0] and rel[0] < rel[1]


def test_sem_rel_uses_usable_rows_only_and_is_nan_at_zero_magnitude():
    h1, h2 = _prior_collapsed_stack(n=6)
    h1 = np.column_stack([h1, np.zeros(6)])
    h2 = np.column_stack([h2, np.zeros(6)])
    rel = reliability_per_feature(h1, h2, "sem_rel")
    assert np.isnan(rel[2]) and np.isfinite(rel[:2]).all()
    with_nan = np.vstack([h1, np.full((1, 3), np.nan)]), np.vstack([h2, np.full((1, 3), np.nan)])
    np.testing.assert_array_equal(reliability_per_feature(*with_nan, "sem_rel"), rel)


def test_filter_sem_keeps_the_prior_collapsed_feature_sem_rel_the_stable_large_one():
    h1, h2 = _prior_collapsed_stack()
    ctx = FoldContext(fold_id=0, aux={"half1": h1, "half2": h2})
    assert ReliabilityFilter("sem", top_k=1).fit(None, None, ctx=ctx).mask_.tolist() == [False, True]
    assert ReliabilityFilter("sem_rel", top_k=1).fit(None, None, ctx=ctx).mask_.tolist() == [True, False]


def test_filter_never_keeps_a_zero_magnitude_feature_under_sem_rel():
    h1, h2 = _prior_collapsed_stack(n=8)
    h1, h2 = np.column_stack([np.zeros(8), h1]), np.column_stack([np.zeros(8), h2])
    filt = ReliabilityFilter("sem_rel", top_k=3).fit(None, None, ctx=FoldContext(0, aux={"half1": h1, "half2": h2}))
    assert filt.mask_.tolist() == [False, True, True]


# --- R120 / R127: the criterion is refused at settings time ---------------------------------------

@pytest.mark.parametrize("cls", [ClassificationSettings, TuningSettings, CVRegressionSettings])
@pytest.mark.parametrize("bad", ["icc_c", "SEM", "sem_rel ", None])
def test_ml_settings_refuse_any_criterion_but_sem_and_sem_rel(cls, bad):
    with pytest.raises(ValueError, match=r"higher-is-better.*'sem', 'sem_rel'|'sem', 'sem_rel'"):
        cls(reliability_criterion=bad)


@pytest.mark.parametrize("cls", [ClassificationSettings, TuningSettings, CVRegressionSettings])
def test_ml_settings_accept_sem_and_sem_rel_and_default_to_sem_rel(cls):
    assert cls().reliability_criterion == "sem_rel"      # D8 amendment 2026-12-07 (the 0.1.0 default)
    assert cls(reliability_criterion="sem").reliability_criterion == "sem"


def test_the_refusal_says_why_and_what_is_accepted():
    assert ML_CRITERIA == ("sem", "sem_rel")
    with pytest.raises(ValueError) as err:
        check_ml_criterion("icc_c")
    msg = str(err.value)
    assert "higher-is-better" in msg and "D8" in msg and "'sem'" in msg and "'sem_rel'" in msg


def test_filter_and_cv_ridge_refuse_icc_c():
    with pytest.raises(InFoldError, match="lowest values"):
        ReliabilityFilter("icc_c", top_k=2)
    X, y, _ = _signal(30, 20, seed=1)
    aux = {"half1": X, "half2": X + 0.1}
    with pytest.raises(CVRegressionError, match="R127"):
        cv_ridge(_ds(X, aux=aux), y, config=CVRidgeConfig(screening="reliability", reliability_criterion="icc_c"),
                 n_permutations=0)


# "sem" results byte-identical to the base (dev/post-presentation at 33b6a53), captured there with
# float.hex: the same bundles / signal as below. From 0.1.0 the default is "sem_rel", so "sem" is set
# explicitly: an explicit "sem" reproduces a run made before 0.1.0.
BASE = {
    "clf_bac": float.fromhex("0x1.c000000000000p-1"),
    "clf_auc": float.fromhex("0x1.e400000000000p-1"),
    "clf_null_bac_sum": float.fromhex("0x1.3200000000000p+2"),
    "clf_coef_sum": float.fromhex("0x1.81376f69ff125p-7"),
    "cvr_r2": float.fromhex("0x1.a26fbf75e664ap-1"),
    "cvr_null_sum": float.fromhex("-0x1.875786f32c3b8p-1"),
    "cvr_weight_sum": float.fromhex("0x1.ee782f88e45f9p-4"),
}


def _cvr_signal():
    X, y, _ = _signal(40, 60, seed=3)
    rng = np.random.default_rng(7)
    aux = {"half1": X + 0.3 * rng.standard_normal(X.shape), "half2": X + 0.3 * rng.standard_normal(X.shape)}
    return _ds(X, aux=aux), y


def _cvr(criterion):
    ds, y = _cvr_signal()
    return cv_ridge(ds, y, config=CVRidgeConfig(screening="reliability", top_k_grid=(10, 30, None), n_repeats=2,
                                                alpha_grid=(0.1, 1.0, 10.0), reliability_criterion=criterion),
                    n_permutations=9)


def test_sem_results_are_byte_identical_to_the_base(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=16, effect_conn="R1->R2", effect=2.0, seed=1)
    res = run_classification(lo, hi, LABEL, settings=ClassificationSettings(top_k=4, n_permutations=8, seed=0,
                                                             reliability_criterion="sem"),
                             results_root=tmp_path / "r", run_id="g")
    m = res.manifest
    assert m["reliability_criterion"] == "sem" and m["settings_echo"]["reliability_criterion"] == "sem"
    assert m["pooled_metrics"]["ec_offdiag"]["bac"] == BASE["clf_bac"]
    assert m["pooled_metrics"]["ec_offdiag"]["auc"] == BASE["clf_auc"]
    assert float(res.blocks["ec_offdiag"].permnull["bac"].sum()) == BASE["clf_null_bac_sum"]
    assert float(np.nansum(res.blocks["ec_offdiag"].features["mean_coef"])) == BASE["clf_coef_sum"]
    r = _cvr("sem")
    assert float(r.observed[0]) == BASE["cvr_r2"]
    assert float(r.r2_null.sum()) == BASE["cvr_null_sum"]
    assert float(r.mean_weight.sum()) == BASE["cvr_weight_sum"]


def test_sem_rel_runs_end_to_end_and_every_runner_echoes_it(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, effect_conn="R1->R2", effect=2.0, seed=2)
    clf = run_classification(lo, hi, LABEL, results_root=tmp_path / "r", run_id="c",
                             settings=ClassificationSettings(top_k=3, n_permutations=4, reliability_criterion="sem_rel"))
    assert clf.manifest["reliability_criterion"] == "sem_rel"
    assert clf.manifest["settings_echo"]["reliability_criterion"] == "sem_rel"
    assert (clf.blocks["ec_offdiag"].cv_folds["n_selected"] == 3).all()
    tune = run_classification_tuning(lo, hi, LABEL, results_root=tmp_path / "r", run_id="t",
                                     settings=TuningSettings(top_k_grid=(2, None), C_grid=(1.0,), n_splits_inner=3,
                                                             reliability_criterion="sem_rel"))
    assert tune.manifest["reliability_criterion"] == "sem_rel"
    assert tune.manifest["settings_echo"]["reliability_criterion"] == "sem_rel"
    r = _cvr("sem_rel")
    assert np.isfinite(r.observed).all() and float(r.observed[0]) != BASE["cvr_r2"]


def test_cv_regression_runner_echoes_sem_rel(tmp_path):
    from bcx_analyze.connectivity import run_cv_regression_features
    rng = np.random.default_rng(0)
    ids = [f"P{i:03d}" for i in range(30)]
    X = pd.DataFrame(rng.standard_normal((30, 12)), index=pd.Index(ids, name="subject_id"),
                     columns=[f"c{j}" for j in range(12)])
    halves = (X + 0.1 * rng.standard_normal(X.shape), X + 0.1 * rng.standard_normal(X.shape))
    table = pd.DataFrame({"subject_id": ids, "score": X["c0"].to_numpy() + rng.standard_normal(30)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cv_regression_features(
            {"blk": X}, halves={"blk": halves}, subject_table=table, definitions={"blk": "toy"},
            results_root=tmp_path, run_id="cvr",
            settings=CVRegressionSettings(outcomes=("score",), screening="reliability", top_k_grid=(4, None),
                                          reliability_criterion="sem_rel", n_repeats=1, n_permutations=3,
                                          alpha_grid=(1.0,)))
    assert res.manifest["screening_reliability_criterion"] == "sem_rel"


# --- R122: class sizes -----------------------------------------------------------------------------

def _unpaired_bundles(tmp_path, n0, n1, seed=0):
    rng = np.random.default_rng(seed)

    def mats(n):
        base = rng.standard_normal((n, len(CONN)))
        return {"ec": base, "a1": base + 0.2 * rng.standard_normal(base.shape),
                "a2": base + 0.2 * rng.standard_normal(base.shape),
                **{k: rng.standard_normal(base.shape) for k in ("fc", "fc1", "fc2")}}

    _write_bundle(tmp_path / "g0" / "export", [f"A{i:03d}" for i in range(n0)], mats(n0))
    _write_bundle(tmp_path / "g1" / "export", [f"B{i:03d}" for i in range(n1)], mats(n1))
    return load_roi_set(tmp_path / "g0", LABEL), load_roi_set(tmp_path / "g1", LABEL)


def test_check_class_subjects_counts_refuses_and_warns():
    groups = np.array([f"S{i}" for i in range(9)])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1])
    with pytest.warns(ClassBalanceWarning, match=r"'lo' \(y=0\).*n_splits=5.*'lo' \(y=0\): 3, 'hi' \(y=1\): 6"):
        assert check_class_subjects(groups, y, n_splits=5, labels={0: "lo", 1: "hi"}) == {0: 3, 1: 6}
    with pytest.raises(ValueError, match=r"at least 2 subjects.*y=0: 1, y=1: 8"):
        check_class_subjects(groups, np.r_[0, np.ones(8, dtype=int)], n_splits=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_class_subjects(groups, y, n_splits=3)                    # every class >= n_splits: silent
        paired_g = np.r_[groups[:3], groups[:3]]
        check_class_subjects(paired_g, np.r_[0, 0, 0, 1, 1, 1], n_splits=5)   # paired (LOSO): silent


def test_classification_refuses_a_class_of_one_subject(tmp_path):
    b0, b1 = _unpaired_bundles(tmp_path, 1, 8)
    with pytest.raises(ValueError, match=r"block 'ec_offdiag'.*at least 2 subjects.*'0' \(y=0\): 1, '1' \(y=1\): 8"):
        run_classification(b0, b1, LABEL, settings=ClassificationSettings(n_permutations=2),
                           results_root=tmp_path / "r", run_id="one")
    with pytest.raises(ValueError, match="at least 2 subjects"):
        run_classification_tuning(b0, b1, LABEL, settings=TuningSettings(top_k_grid=(2,), C_grid=(1.0,)),
                                  results_root=tmp_path / "r", run_id="one_t")


def test_classification_warns_when_a_class_has_fewer_subjects_than_n_splits(tmp_path):
    b0, b1 = _unpaired_bundles(tmp_path, 3, 10)
    with pytest.warns(ClassBalanceWarning, match=r"'0' \(y=0\) has fewer subjects than n_splits=5"):
        res = run_classification(b0, b1, LABEL, settings=ClassificationSettings(n_permutations=2, blocks=("ec_offdiag",)),
                                 results_root=tmp_path / "r", run_id="few")
    assert res.manifest["design"] == "unpaired"


# --- R131: the kernel stack bounds the univariate chunk; values unchanged --------------------------

def test_univariate_chunk_is_bounded_by_the_kernel_stack():
    options = [10, 100, None]
    assert cvregress._univariate_chunk(m=1, n=40, p=50, options=options) == 2 ** 24 // (2 * 40 * 40)
    assert cvregress._univariate_chunk(m=1, n=40, p=76_000, options=options) == 2 ** 24 // 76_000
    assert cvregress._univariate_chunk(m=3, n=10_000, p=5, options=options) == 3       # never below m


def test_univariate_results_are_identical_with_a_tiny_kernel_bound(monkeypatch):
    X, y, _ = _signal(30, 40, seed=5)
    Y = np.column_stack([y, y[::-1]])
    cfg = CVRidgeConfig(screening="univariate", top_k_grid=(5, 20, None), n_repeats=2, alpha_grid=(0.1, 1.0, 10.0))
    ref = cv_ridge(_ds(X), Y, config=cfg, n_permutations=7)
    monkeypatch.setattr(cvregress, "_KERNEL_FLOATS", 1)                 # → one chunk of m = 2 columns
    assert cvregress._univariate_chunk(2, 30, 40, [5, 20, None]) == 2
    got = cv_ridge(_ds(X), Y, config=cfg, n_permutations=7)
    for name in ("metrics", "summary", "folds", "null", "predictions"):
        pd.testing.assert_frame_equal(getattr(got, name), getattr(ref, name), check_exact=True)
    for name in ("mean_weight", "haufe_pattern", "selection_frequency", "observed", "r2_null", "p_perm"):
        np.testing.assert_array_equal(getattr(got, name), getattr(ref, name))


# --- R124: family n_tests = the tests BH counted ---------------------------------------------------

def test_family_n_tests_counts_finite_p_only(tmp_path):
    bundle, table = _cohort(tmp_path)
    features, _, _ = _derived_twin(bundle, ("ec_offdiag", "ec_self"))
    seg = features["ec_offdiag"][["R1->R2", "R2->R3"]] - features["ec_offdiag"][["R2->R1", "R3->R2"]].to_numpy()
    seg.columns = ["seg12", "seg23"]
    age = table.assign(sid=table["subject_id"].astype(str)).set_index("sid")["age"]
    seg["cov"] = 2.0 * age.reindex(seg.index).to_numpy() + 1.0         # = a covariate: degenerate, NaN p
    glob = features["ec_self"].mean(axis=1).to_frame("all")
    fams = {"pair": {"seg": None, "glob": None}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = _run_features(tmp_path, {"seg": seg, "glob": glob}, {"seg": None, "glob": None}, table,
                            settings=_settings(families=fams))
    t = got.families.table
    assert len(t) == 4 and int(t["p_perm"].isna().sum()) == 1
    assert got.manifest["family_summary"]["pair"]["n_tests"] == 3


# --- R129 / R130: clustering -----------------------------------------------------------------------

def test_kmeans_fit_refuses_no_more_distinct_points_than_k():
    Z = np.repeat(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), [3, 2, 3], axis=0)   # 8 rows, 3 distinct
    with pytest.raises(ClusteringError, match=r"k=4 needs more than 4 distinct points.*3 distinct row\(s\) among 8"):
        kmeans_fit(Z, 4)
    with pytest.raises(ClusteringError, match="3 distinct"):
        kmeans_fit(Z, 3)
    assert len(kmeans_fit(Z, 2).sizes) == 2                                                  # k < distinct: runs


def test_cluster_run_refuses_too_few_distinct_rows(tmp_path):
    t = _table()
    blobs = np.where(t.index % 3 == 0, 10.0, np.where(t.index % 3 == 1, 20.0, 30.0))
    for c in INPUTS:
        t[c] = blobs + (0.0 if c == "symptom_a" else 1.0)
    with pytest.raises(ClusteringError, match=r"hold only 3 distinct row\(s\); the largest K \(4\)"):
        run_clustering(t, INPUTS, k=2, n_boot=5, results_root=tmp_path, run_id="d")


def test_cluster_order_note_points_to_cluster_means():
    assert "same way" in CLUSTER_ORDER and "cluster_means" in CLUSTER_ORDER


def test_check_ml_criterion_returns_its_input():
    assert check_ml_criterion("sem_rel") == "sem_rel"
