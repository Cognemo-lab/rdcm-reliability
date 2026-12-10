"""End-to-end test for the classification-tuning connectivity runner (D27)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity import TuningSettings, run_classification_tuning
from bcx_analyze.core.results import TuningBlockResults, read_results
from bcx_analyze.core.tuning import NESTED_FOLD_COLUMNS, SWEEP_COLUMNS
from test_covariates_run import COVS, _table
from test_nbs_run import _graph_bundles
from test_massuniv_run import LABEL

SMALL = TuningSettings(top_k_grid=(5, 10, None), C_grid=(0.1, 1.0), n_splits_inner=3)
P = 56                                                   # 8 ROIs → 56 off-diagonal edges


def test_end_to_end_writes_artifact_and_manifest(tmp_path):
    lo, hi = _graph_bundles(tmp_path, n_subj=16, seed=1)
    t0 = time.perf_counter()
    res = run_classification_tuning(
        lo, hi, LABEL, settings=SMALL, results_root=tmp_path / "results", run_id="tune_test",
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 60

    d = Path(tmp_path / "results" / "tune_test")
    assert (d / "manifest.json").is_file()
    for block in ("ec_offdiag", "fc"):
        assert (d / f"sweep_{block}.parquet").is_file()
        assert (d / f"nested_folds_{block}.parquet").is_file()
        assert isinstance(res.blocks[block], TuningBlockResults)

    m = res.manifest
    assert m["schema_version"] == "1"
    assert m["analysis"] == "classification_tuning"
    assert m["design"] == "paired" and m["model"] == "logreg"
    assert m["blocks"] == ["ec_offdiag", "fc"]
    assert m["primary_block"] == "ec_offdiag" and m["comparison_block"] == "fc"
    assert m["cv"] == {"n_splits_outer": 5, "n_splits_inner": 3,
                       "grouping": "subject", "inner_splitter": "GroupKFold"}
    assert m["reliability_criterion"] == "sem_rel" and m["select_by"] == "bac"   # the default from 0.1.0
    assert m["grid"] == {"top_k_grid": [5, 10, None], "C_grid": [0.1, 1.0]}
    assert m["permutation"] is None and "not permutation-tested" in m["permutation_note"]
    assert "OPTIMISTIC" in m["sweep_note"]
    assert m["covariates"] == [] and m["confound_adjustment"] is None
    assert set(m["exclusion_report"]) == {"ec_offdiag", "fc"}
    assert set(m["ec_symmetry"]) == {"0", "1"}
    assert set(m["source_bundles"]) == {"0", "1"}
    assert m["settings_echo"]["top_k_grid"] == [5, 10, None]
    assert m["settings_echo"]["n_splits_inner"] == 3 and m["settings_echo"]["seed"] == 0
    for key in ("per_block", "sweep_best", "nested_pooled", "nested_choices", "reference_fixed"):
        assert set(m[key]) == {"ec_offdiag", "fc"}, key

    pb = m["per_block"]["ec_offdiag"]
    assert pb == {"n_subjects": 16, "n_samples": 32, "n_features": P, "n_grid_points": 6,
                  "component": "ec_offdiag"}                     # D32 per-block component

    ec = res.blocks["ec_offdiag"]
    assert list(ec.sweep.columns) == list(SWEEP_COLUMNS)
    assert list(ec.nested_folds.columns) == list(NESTED_FOLD_COLUMNS)
    assert ec.sweep["top_k"].tolist() == [5, 5, 10, 10, P, P]        # None → P, grid order
    assert ec.sweep["C"].tolist() == [0.1, 1.0] * 3
    np.testing.assert_allclose(ec.sweep["n_selected_mean"], ec.sweep["top_k"])
    assert (ec.sweep["n_folds"] == 16).all()
    assert len(ec.nested_folds) == 16                              # paired → LOSO outer
    assert (ec.nested_folds["n_train"] == 30).all() and (ec.nested_folds["n_test"] == 2).all()
    assert set(ec.nested_folds["chosen_top_k"]) <= {5, 10, P}
    assert set(ec.nested_folds["chosen_C"]) <= {0.1, 1.0}
    assert (ec.nested_folds["n_selected"] == ec.nested_folds["chosen_top_k"]).all()

    # sweep_best is the max-BAC sweep row; nested_pooled is the honest number
    best = m["sweep_best"]["ec_offdiag"]
    assert set(best) == {"top_k", "C", "bac", "auc"}
    assert best["bac"] == ec.sweep["bac"].max()
    assert set(m["nested_pooled"]["ec_offdiag"]) == {"acc", "sensitivity", "specificity", "bac", "auc"}
    assert m["nested_pooled"]["ec_offdiag"]["bac"] > 0.7            # planted EC clique decodes

    # nested_choices: per-fold value counts, JSON-keyed, summing to n outer folds
    ch = m["nested_choices"]["ec_offdiag"]
    assert set(ch) == {"top_k", "C"}
    assert sum(ch["top_k"].values()) == 16 and sum(ch["C"].values()) == 16
    assert set(ch["top_k"]) <= {"5", "10", str(P)}

    # reference_fixed: the original placeholder min(500, P)=56 at C=1.0 IS in this grid (via None)
    ref = m["reference_fixed"]["ec_offdiag"]
    assert ref["top_k"] == P and ref["C"] == 1.0
    assert ref["bac"] == ec.sweep.loc[(ec.sweep["top_k"] == P) & (ec.sweep["C"] == 1.0), "bac"].item()
    assert m["reference_setting"]["top_k"] == 500

    # what is on disk is what was returned
    on_disk = json.loads((d / "manifest.json").read_text())
    assert on_disk["nested_pooled"] == m["nested_pooled"]
    again = read_results(d)
    pd.testing.assert_frame_equal(again.blocks["fc"].sweep, res.blocks["fc"].sweep)


def test_reference_fixed_is_null_when_grid_lacks_it(tmp_path):
    lo, hi = _graph_bundles(tmp_path, n_subj=10, seed=2)
    settings = TuningSettings(top_k_grid=(5, 10), C_grid=(0.1,), n_splits_inner=3,
                              blocks=("ec_offdiag",))
    res = run_classification_tuning(
        lo, hi, LABEL, settings=settings, results_root=tmp_path / "results", run_id="tune_noref",
    )
    assert res.manifest["reference_fixed"] == {"ec_offdiag": None}
    assert res.manifest["blocks"] == ["ec_offdiag"]
    assert res.manifest["per_block"]["ec_offdiag"]["n_grid_points"] == 2
    assert set(res.blocks) == {"ec_offdiag"}


def test_default_run_id_prefix_and_other_artifact_types_still_read(tmp_path):
    from bcx_analyze.connectivity import (
        ClassificationSettings, NbsSettings, run_classification, run_nbs,
    )
    from bcx_analyze.core.results import ClassificationBlockResults, NbsBlockResults

    lo, hi = _graph_bundles(tmp_path, n_subj=10, seed=3)
    root = tmp_path / "results"
    res = run_classification_tuning(
        lo, hi, LABEL, results_root=root,
        settings=TuningSettings(top_k_grid=(5,), C_grid=(1.0,), n_splits_inner=3,
                                blocks=("ec_offdiag",)),
    )
    assert res.run_id.startswith("tune_") and res.run_id.endswith("Z")
    run_classification(lo, hi, LABEL, results_root=root, run_id="clf",
                       settings=ClassificationSettings(top_k=5, n_permutations=3))
    run_nbs(lo, hi, LABEL, results_root=root, run_id="nbs", settings=NbsSettings(n_permutations=5))
    assert isinstance(read_results(root / "clf").blocks["ec_offdiag"], ClassificationBlockResults)
    assert isinstance(read_results(root / "nbs").blocks["ec_offdiag"], NbsBlockResults)
    assert isinstance(read_results(root / res.run_id).blocks["ec_offdiag"], TuningBlockResults)


def test_covariates_run_records_manifest_and_residualiser_sits_inside_nested_loop(tmp_path):
    lo, hi = _graph_bundles(tmp_path, n_subj=16, seed=4)
    # None must be in the grid: SEM is ~uniform across this fixture's edges, so a
    # small top_k picks a near-random subset that misses most of the planted clique
    settings = TuningSettings(top_k_grid=(5, None), C_grid=(1.0,), n_splits_inner=3,
                              blocks=("ec_offdiag",))
    kw = dict(results_root=tmp_path / "results")

    # subject-level covariates (age, hr) from the covariates_run fixtures: recorded,
    # and orthogonal to a paired contrast, so the effect survives
    adj = run_classification_tuning(
        lo, hi, LABEL, settings=TuningSettings(**{**settings.__dict__, "covariates": COVS}),
        run_id="tune_cov", covariates_table=_table(lo), **kw,
    )
    m = adj.manifest
    assert m["covariates"] == list(COVS)
    assert m["confound_adjustment"] == "ols_residualization_in_fold"
    assert m["settings_echo"]["covariates"] == list(COVS)
    assert m["nested_pooled"]["ec_offdiag"]["bac"] > 0.7

    # a per-session covariate that IS the condition: residualising it inside every
    # fold (inner and outer) strips the contrast, so the tuned procedure falls to
    # chance — proof the residualiser runs inside the nested loop, not once outside
    subs = list(lo.subject_ids)
    table = pd.DataFrame({
        "subject_id": subs * 2,
        "condition": ["0"] * len(subs) + ["1"] * len(subs),
        "hr": [60.0] * len(subs) + [80.0] * len(subs),
    })
    raw = run_classification_tuning(lo, hi, LABEL, settings=settings, run_id="raw", **kw)
    nulled = run_classification_tuning(
        lo, hi, LABEL, settings=TuningSettings(**{**settings.__dict__, "covariates": ("hr",)}),
        run_id="nulled", covariates_table=table, **kw,
    )
    assert raw.manifest["nested_pooled"]["ec_offdiag"]["bac"] > 0.7
    assert nulled.manifest["nested_pooled"]["ec_offdiag"]["bac"] <= 0.65
    assert (nulled.blocks["ec_offdiag"].sweep["bac"] <= 0.65).all()


def test_settings_table_mismatch_errors_before_writing(tmp_path):
    import pytest

    lo, hi = _graph_bundles(tmp_path, n_subj=8, seed=5)
    kw = dict(results_root=tmp_path / "results")
    with pytest.raises(ValueError, match="no covariates_table was given"):
        run_classification_tuning(lo, hi, LABEL, settings=TuningSettings(covariates=("age",)), **kw)
    with pytest.raises(ValueError, match="settings.covariates is empty"):
        run_classification_tuning(lo, hi, LABEL, covariates_table=_table(lo), **kw)
    assert not (tmp_path / "results").exists()
