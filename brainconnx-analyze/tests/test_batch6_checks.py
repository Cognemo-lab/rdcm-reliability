"""Before the 0.1.0 tag: the ML screen's default "sem_rel" (D8 amendment 2026-12-07) and
triage batch 6 / sitting 12's before-tag rows R133 (PLSC difference covariates) and R138 (the FC-EC
replay's BSR set). R135-R137 and R139 are wording only."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    ClassificationSettings,
    CVRegressionSettings,
    PlscSettings,
    TuningSettings,
    run_classification,
    run_classification_tuning,
    run_cv_regression_features,
    run_plsc,
)
from bcx_analyze.connectivity.compare_run import _SET_DEFS, _SET_RULES, BSR_THRESHOLD, _set_mask
from bcx_analyze.connectivity.plsc_run import (
    SIGN_CONVENTION,
    DifferenceCovariateWarning,
    constant_within_subject,
    plsc_dataset,
)
from bcx_analyze.core.cvregress import CVRidgeConfig
from bcx_analyze.core.infold import ReliabilityFilter
from test_massuniv_run import LABEL, _paired_bundles
from test_plsc_run import FAST
from test_plsc_run import LABEL as PLSC_LABEL
from test_plsc_run import _bundles, _table

FOLDERS = ("placebo", "Drug")


# --- task 1: the default is "sem_rel" everywhere ---------------------------------------------

def test_core_defaults_are_sem_rel():
    assert CVRidgeConfig().reliability_criterion == "sem_rel"
    assert ReliabilityFilter(top_k=1).criterion == "sem_rel"
    assert ReliabilityFilter("sem", top_k=1).criterion == "sem"          # still accepted


def test_each_runner_default_manifest_echoes_sem_rel(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, effect_conn="R1->R2", effect=2.0, seed=4)
    clf = run_classification(lo, hi, LABEL, results_root=tmp_path / "r", run_id="c",
                             settings=ClassificationSettings(top_k=3, n_permutations=4))
    assert clf.manifest["reliability_criterion"] == "sem_rel"
    assert clf.manifest["settings_echo"]["reliability_criterion"] == "sem_rel"
    tune = run_classification_tuning(lo, hi, LABEL, results_root=tmp_path / "r", run_id="t",
                                     settings=TuningSettings(top_k_grid=(2, None), C_grid=(1.0,), n_splits_inner=3))
    assert tune.manifest["reliability_criterion"] == "sem_rel"
    assert tune.manifest["settings_echo"]["reliability_criterion"] == "sem_rel"

    rng = np.random.default_rng(0)
    ids = [f"P{i:03d}" for i in range(30)]
    X = pd.DataFrame(rng.standard_normal((30, 12)), index=pd.Index(ids, name="subject_id"),
                     columns=[f"c{j}" for j in range(12)])
    halves = (X + 0.1 * rng.standard_normal(X.shape), X + 0.1 * rng.standard_normal(X.shape))
    table = pd.DataFrame({"subject_id": ids, "score": X["c0"].to_numpy() + rng.standard_normal(30)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cvr = run_cv_regression_features(
            {"blk": X}, halves={"blk": halves}, subject_table=table, definitions={"blk": "toy"},
            results_root=tmp_path, run_id="cvr",
            settings=CVRegressionSettings(outcomes=("score",), screening="reliability", top_k_grid=(4, None),
                                          n_repeats=1, n_permutations=3, alpha_grid=(1.0,)))
    assert cvr.manifest["screening_reliability_criterion"] == "sem_rel"
    assert cvr.manifest["settings_echo"]["reliability_criterion"] == "sem_rel"


def test_default_classification_is_explicit_sem_rel(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, effect_conn="R1->R2", effect=2.0, seed=4)
    kw = dict(top_k=3, n_permutations=4, seed=0)
    a = run_classification(lo, hi, LABEL, results_root=tmp_path / "r", run_id="d",
                           settings=ClassificationSettings(**kw))
    b = run_classification(lo, hi, LABEL, results_root=tmp_path / "r", run_id="e",
                           settings=ClassificationSettings(reliability_criterion="sem_rel", **kw))
    assert a.manifest["pooled_metrics"] == b.manifest["pooled_metrics"]
    pd.testing.assert_frame_equal(a.blocks["ec_offdiag"].features, b.blocks["ec_offdiag"].features)
    pd.testing.assert_frame_equal(a.blocks["ec_offdiag"].permnull, b.blocks["ec_offdiag"].permnull)


# --- R133: covariates constant within subject cancel in the difference ------------------------

def _with_age(table: pd.DataFrame, seed=1) -> pd.DataFrame:
    """Add a subject-level ``age`` (equal in both sessions) to the long table."""
    rng = np.random.default_rng(seed)
    age = {s: float(rng.normal(40, 10)) for s in table["subject_id"].unique()}
    out = table.copy()
    out["age"] = out["subject_id"].map(age)
    return out


def _diff_settings(**kw):
    return PlscSettings(mode="behavioural", blocks=("ec_offdiag", "fc"), y_columns=("score",),
                        behav_x="difference", **FAST, **kw)


def test_constant_within_subject_detection_is_nan_aware():
    groups = np.array(["a", "a", "b", "b", "c", "c"], dtype=object)
    C = np.array([[1.0, 5.0, 1.0, np.nan],
                  [1.0, 6.0, 1.0, np.nan],
                  [2.0, 7.0, np.nan, np.nan],
                  [2.0, 7.0, 3.0, np.nan],
                  [3.0, 8.0, 4.0, np.nan],
                  [3.0, 8.0, 4.0, 1.0]])
    assert constant_within_subject(C, groups, ["age", "hr", "sex", "empty"]) == ["age", "sex"]


def test_difference_warns_and_lists_cancelled_covariates_values_unchanged(tmp_path):
    lo, hi = _bundles(tmp_path, n=20)
    table = _with_age(_table(lo, labels=FOLDERS))
    kw = dict(folder_labels=FOLDERS, subject_table=table)
    with pytest.warns(DifferenceCovariateWarning, match=r"\['age'\].*NOT adjusted"):
        res = run_plsc(lo, hi, PLSC_LABEL, settings=_diff_settings(covariates=("age", "hr")),
                       results_root=tmp_path / "r", run_id="a", covariates_table=table, **kw)
    m = res.manifest
    assert m["covariates_cancelled_by_difference"] == ["age"]           # hr varies between sessions
    assert m["covariates"] == ["age", "hr"]

    # age alone: the difference is the unadjusted one (to rounding), as R133 found
    with pytest.warns(DifferenceCovariateWarning):
        only_age = run_plsc(lo, hi, PLSC_LABEL, settings=_diff_settings(covariates=("age",)),
                            results_root=tmp_path / "r", run_id="b", covariates_table=table, **kw)
    none = run_plsc(lo, hi, PLSC_LABEL, settings=_diff_settings(), results_root=tmp_path / "r", run_id="n", **kw)
    assert only_age.manifest["covariates_cancelled_by_difference"] == ["age"]
    assert none.manifest["covariates_cancelled_by_difference"] is None
    for block in ("ec_offdiag", "fc"):
        a = plsc_dataset(lo, hi, block, settings=_diff_settings(covariates=("age",)),
                         covariates_table=table, **kw)
        n = plsc_dataset(lo, hi, block, settings=_diff_settings(), **kw)
        assert a.cancelled_covariates == ["age"] and n.cancelled_covariates == []
        np.testing.assert_allclose(a.dataset.X, n.dataset.X, atol=1e-12)
        np.testing.assert_allclose(only_age.blocks[block].lvs["singular_value"],
                                   none.blocks[block].lvs["singular_value"], rtol=1e-10)


def test_no_warning_when_every_covariate_varies_and_key_null_outside_difference(tmp_path):
    lo, hi = _bundles(tmp_path, n=20)
    table = _with_age(_table(lo, labels=FOLDERS))
    kw = dict(folder_labels=FOLDERS, results_root=tmp_path / "r")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DifferenceCovariateWarning)
        res = run_plsc(lo, hi, PLSC_LABEL, settings=_diff_settings(covariates=("hr",)), run_id="h",
                       subject_table=table, covariates_table=table, **kw)
        assert res.manifest["covariates_cancelled_by_difference"] == []
        single = run_plsc(lo, hi, PLSC_LABEL, run_id="s", subject_table=table, covariates_table=table,
                          settings=PlscSettings(mode="behavioural", blocks=("ec_offdiag",), y_columns=("score",),
                                                behav_x="Drug", covariates=("age",), **FAST), **kw)
        assert single.manifest["covariates_cancelled_by_difference"] is None
        task = run_plsc(lo, hi, PLSC_LABEL, settings=PlscSettings(blocks=("ec_offdiag",), covariates=("age",), **FAST),
                        run_id="t", covariates_table=table, **kw)
        assert task.manifest["covariates_cancelled_by_difference"] is None


# --- R135: first / second folder wording --------------------------------------------------------

def test_task_sign_convention_names_first_and_second_folder():
    text = SIGN_CONVENTION["task"]
    assert "first folder, second folder" in text and "higher in the second folder" in text
    assert "low folder" not in text and "high folder" not in text


# --- R138: |BSR| >= threshold, as the figures --------------------------------------------------

def test_bsr_set_counts_a_feature_exactly_at_the_threshold():
    assert _SET_RULES["bsr"] == ("bsr", "abs_ge", BSR_THRESHOLD)
    feats = pd.DataFrame({"bsr": [BSR_THRESHOLD, -BSR_THRESHOLD, np.nextafter(BSR_THRESHOLD, 0.0), 3.0, np.nan]})
    assert _set_mask(feats, "bsr").tolist() == [True, True, False, True, False]
    assert _SET_DEFS["bsr"] == f"|LV1 bsr| >= {BSR_THRESHOLD}"
