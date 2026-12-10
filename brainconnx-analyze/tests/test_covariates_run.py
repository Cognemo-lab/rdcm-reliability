"""Both connectivity runners with a covariates table (D6) on the toy bundles."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    ClassificationSettings,
    MassUnivSettings,
    run_classification,
    run_mass_univariate,
)
from test_massuniv_run import LABEL, _paired_bundles

COVS = ("age", "hr")


def _table(bundle_low, seed=0):
    rng = np.random.default_rng(seed)
    subs = list(bundle_low.subject_ids)
    return pd.DataFrame({
        "subject_id": subs,
        "age": rng.uniform(20, 60, size=len(subs)).round(1),
        "hr": rng.uniform(55, 80, size=len(subs)).round(0),
    })


def test_massuniv_manifest_records_covariates(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=16, effect=1.5, seed=1)
    res = run_mass_univariate(
        lo, hi, LABEL, settings=MassUnivSettings(n_permutations=50, seed=0, covariates=COVS),
        results_root=tmp_path / "results", run_id="mu_cov", covariates_table=_table(lo),
    )
    m = res.manifest
    assert m["covariates"] == list(COVS)
    assert m["confound_adjustment"] == "ols_residualization_pre_test"
    assert m["settings_echo"]["covariates"] == list(COVS)
    on_disk = json.loads((tmp_path / "results" / "mu_cov" / "manifest.json").read_text())
    assert on_disk["covariates"] == list(COVS)
    # planted paired effect is orthogonal to a subject-level covariate: still detected
    assert res.blocks["ec_offdiag"].features.loc["R1->R2", "p_unc"] < 1e-3


def test_massuniv_manifest_without_covariates(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, effect=1.5, seed=1)
    res = run_mass_univariate(
        lo, hi, LABEL, settings=MassUnivSettings(n_permutations=30, seed=0),
        results_root=tmp_path / "results", run_id="mu_plain",
    )
    assert res.manifest["covariates"] == []
    assert res.manifest["confound_adjustment"] is None
    assert res.manifest["settings_echo"]["covariates"] == []


def test_massuniv_csv_path_table_accepted(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, effect=1.5, seed=1)
    path = tmp_path / "cov.csv"
    _table(lo).to_csv(path, index=False)
    res = run_mass_univariate(
        lo, hi, LABEL, settings=MassUnivSettings(n_permutations=30, seed=0, covariates=("age",)),
        results_root=tmp_path / "results", run_id="mu_csv", covariates_table=path,
    )
    assert res.manifest["covariates"] == ["age"]


def test_massuniv_adjustment_changes_features_when_confound_is_condition_linked(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=16, effect=1.5, seed=1)
    # Per-session covariate that IS the condition (hr higher in high): residualising
    # on it removes the paired contrast — D6 caveat (a), made visible.
    subs = list(lo.subject_ids)
    table = pd.DataFrame({
        "subject_id": subs * 2,
        "condition": ["0"] * len(subs) + ["1"] * len(subs),
        "hr": [60.0] * len(subs) + [80.0] * len(subs),
    })
    kw = dict(results_root=tmp_path / "results")
    raw = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(n_permutations=30),
                              run_id="raw", **kw)
    adj = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(n_permutations=30, covariates=("hr",)),
                              run_id="adj", covariates_table=table, **kw)
    assert raw.blocks["ec_offdiag"].features.loc["R1->R2", "p_unc"] < 1e-3
    t_adj = adj.blocks["ec_offdiag"].features.loc["R1->R2", "t"]
    assert not np.isfinite(t_adj) or abs(t_adj) < 1e-6


def test_classification_manifest_records_covariates(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=14, effect=2.0, seed=1)
    res = run_classification(
        lo, hi, LABEL,
        settings=ClassificationSettings(top_k=4, n_permutations=5, seed=0, covariates=COVS),
        results_root=tmp_path / "results", run_id="clf_cov", covariates_table=_table(lo),
    )
    m = res.manifest
    assert m["covariates"] == list(COVS)
    assert m["confound_adjustment"] == "ols_residualization_in_fold"
    assert m["settings_echo"]["covariates"] == list(COVS)
    assert (res.blocks["ec_offdiag"].cv_folds["n_selected"] == 4).all()
    assert len(res.blocks["ec_offdiag"].permnull) == 5


def test_classification_manifest_without_covariates(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, effect=2.0, seed=1)
    res = run_classification(
        lo, hi, LABEL, settings=ClassificationSettings(top_k=4, n_permutations=3, seed=0),
        results_root=tmp_path / "results", run_id="clf_plain",
    )
    assert res.manifest["covariates"] == []
    assert res.manifest["confound_adjustment"] is None
    assert res.manifest["settings_echo"]["covariates"] == []


@pytest.mark.parametrize("runner, settings_cls", [
    (run_mass_univariate, MassUnivSettings),
    (run_classification, ClassificationSettings),
])
def test_settings_table_mismatch_errors(tmp_path, runner, settings_cls):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, effect=1.0, seed=1)
    kw = dict(results_root=tmp_path / "results")
    with pytest.raises(ValueError, match="no covariates_table was given"):
        runner(lo, hi, LABEL, settings=settings_cls(n_permutations=3, covariates=("age",)), **kw)
    with pytest.raises(ValueError, match="settings.covariates is empty"):
        runner(lo, hi, LABEL, settings=settings_cls(n_permutations=3),
               covariates_table=_table(lo), **kw)
    assert not (tmp_path / "results").exists()


def test_missing_subject_in_table_surfaces_from_runner(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, effect=1.0, seed=1)
    table = _table(lo).iloc[:-1]
    with pytest.raises(ValueError, match="no matching subject-table row"):
        run_mass_univariate(
            lo, hi, LABEL, settings=MassUnivSettings(n_permutations=3, covariates=("age",)),
            results_root=tmp_path / "results", covariates_table=table,
        )
