"""End-to-end test for the NBS connectivity runner (interface ③ §3.6, D17)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import NbsError, NbsSettings, load_roi_set, run_nbs
from bcx_analyze.core.results import (
    NBS_COMPONENT_COLUMNS,
    NBS_EDGE_COLUMNS,
    NBS_PERMNULL_COLUMNS,
    NbsBlockResults,
)
from test_massuniv_run import ALL_MATRICES, LABEL, _write_bundle, conn_labels

ROIS = [f"R{i}" for i in range(8)]                     # 8 nodes, 56 directed edges
CONN = conn_labels(ROIS)
CLUSTER_NODES = ["R0", "R1", "R2", "R3"]
CLUSTER_EDGES = [f"{s}->{t}" for s in CLUSTER_NODES for t in CLUSTER_NODES if s != t]
N_PERM = 40


def _graph_bundles(tmp_path, *, n_subj=16, effect_edges=CLUSTER_EDGES, effect=1.0, seed=0):
    """Paired low/high 8-ROI bundles with a planted EC effect on ``effect_edges`` in HIGH."""
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    n_conn = len(CONN)
    low_base = rng.standard_normal((n_subj, n_conn))
    high_base = low_base + rng.standard_normal((n_subj, n_conn)) * 0.3
    for e in effect_edges:
        high_base[:, CONN.index(e)] += effect

    def _mats(base):
        return {
            "ec": base,
            "a1": base + rng.standard_normal((n_subj, n_conn)) * 0.2,
            "a2": base + rng.standard_normal((n_subj, n_conn)) * 0.2,
            "fc": rng.standard_normal((n_subj, n_conn)),
            "fc1": rng.standard_normal((n_subj, n_conn)),
            "fc2": rng.standard_normal((n_subj, n_conn)),
        }

    _write_bundle(tmp_path / "low" / "export", subs, _mats(low_base), rois=ROIS)
    _write_bundle(tmp_path / "high" / "export", subs, _mats(high_base), rois=ROIS)
    return load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)


def test_end_to_end_writes_artifact_and_manifest(tmp_path):
    lo, hi = _graph_bundles(tmp_path, seed=1)
    res = run_nbs(
        lo, hi, LABEL, settings=NbsSettings(n_permutations=N_PERM, seed=0),
        results_root=tmp_path / "results", run_id="nbs_test",
    )

    d = Path(tmp_path / "results" / "nbs_test")
    assert (d / "manifest.json").is_file()
    for block in ("ec_offdiag", "fc"):
        for kind in ("components", "permnull", "edges"):
            assert (d / f"{kind}_{block}.parquet").is_file()
        assert isinstance(res.blocks[block], NbsBlockResults)

    m = res.manifest
    assert m["schema_version"] == "1"
    assert m["analysis"] == "nbs_2group"
    assert m["design"] == "paired" and m["test"] == "paired_t"
    assert m["blocks"] == ["ec_offdiag", "fc"]
    assert m["primary_block"] == "ec_offdiag" and m["comparison_block"] == "fc"
    assert m["threshold_p"] == 0.001 and m["df"] == 15.0
    assert m["threshold_t"] == pytest.approx(4.0728, abs=1e-3)      # t.isf(0.0005, 15)
    assert m["threshold_by_block"]["fc"]["threshold_t"] == m["threshold_t"]
    assert m["tail"] == "both" and m["rule"] == "symmetrise" and m["statistic"] == "extent"
    assert m["n_permutations"] == N_PERM
    assert m["covariates"] == [] and m["confound_adjustment"] is None
    assert set(m["exclusion_report"]) == {"ec_offdiag", "fc"}
    assert set(m["source_bundles"]) == {"0", "1"}
    assert m["settings_echo"]["seed"] == 0 and m["settings_echo"]["threshold_p"] == 0.001

    pb = m["per_block"]["ec_offdiag"]
    assert pb["n_subjects"] == 16 and pb["n_samples"] == 32
    assert pb["n_features"] == 56 and pb["n_nodes"] == 8
    assert pb["n_components"] == 1 and pb["n_significant_components"] == 1
    assert pb["n_suprathreshold"] == 12

    # the planted 4-node clique is the one component; symmetrise counts 6 pairs
    ec = res.blocks["ec_offdiag"]
    assert list(ec.components.columns) == list(NBS_COMPONENT_COLUMNS)
    assert list(ec.permnull.columns) == list(NBS_PERMNULL_COLUMNS)
    assert list(ec.edges.columns) == list(NBS_EDGE_COLUMNS)
    comp = ec.components.iloc[0]
    assert comp["n_edges"] == 12 and comp["n_nodes"] == 4 and comp["extent"] == 6
    assert comp["p_fwer"] < 0.1
    assert set(ec.edges.index[ec.edges["component_id"] == 0]) == set(CLUSTER_EDGES)
    assert (ec.edges.loc[CLUSTER_EDGES, "suprathreshold"]).all()
    assert len(ec.permnull) == N_PERM
    # FC is noise here: no significant component
    fc = res.blocks["fc"]
    assert m["per_block"]["fc"]["n_significant_components"] == 0
    assert (fc.components["p_fwer"] >= 0.05).all()


def test_identical_bundles_run_clean_with_zero_components(tmp_path):
    rng = np.random.default_rng(0)
    subs = [f"Subject{i:03d}" for i in range(10)]
    mats = {key: rng.standard_normal((10, len(CONN))) for key in ALL_MATRICES}
    _write_bundle(tmp_path / "low" / "export", subs, mats, rois=ROIS)
    _write_bundle(tmp_path / "high" / "export", subs, mats, rois=ROIS)
    lo, hi = load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)

    res = run_nbs(
        lo, hi, LABEL, settings=NbsSettings(n_permutations=10, seed=0),
        results_root=tmp_path / "results", run_id="nbs_same",
    )
    for block in ("ec_offdiag", "fc"):
        pb = res.manifest["per_block"][block]
        assert pb["n_suprathreshold"] == 0 and pb["n_components"] == 0
        b = res.blocks[block]
        assert len(b.components) == 0 and (b.permnull["max_stat"] == 0).all()
        assert (b.edges["component_id"] == -1).all() and not b.edges["suprathreshold"].any()


def test_covariates_flow_through_manifest_and_change_the_result(tmp_path):
    lo, hi = _graph_bundles(tmp_path, seed=2)
    subs = list(lo.subject_ids)
    # per-session covariate that IS the condition: residualising removes the contrast
    table = pd.DataFrame({
        "subject_id": subs * 2,
        "condition": ["0"] * len(subs) + ["1"] * len(subs),
        "hr": [60.0] * len(subs) + [80.0] * len(subs),
    })
    kw = dict(results_root=tmp_path / "results")
    raw = run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=N_PERM), run_id="raw", **kw)
    adj = run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=N_PERM, covariates=("hr",)),
                  run_id="adj", covariates_table=table, **kw)
    assert adj.manifest["covariates"] == ["hr"]
    assert adj.manifest["confound_adjustment"] == "ols_residualization_pre_test"
    assert adj.manifest["settings_echo"]["covariates"] == ["hr"]
    on_disk = json.loads((tmp_path / "results" / "adj" / "manifest.json").read_text())
    assert on_disk["covariates"] == ["hr"]
    assert raw.manifest["per_block"]["ec_offdiag"]["n_components"] == 1
    assert adj.manifest["per_block"]["ec_offdiag"]["n_suprathreshold"] == 0
    assert not np.allclose(raw.blocks["ec_offdiag"].edges["t"], adj.blocks["ec_offdiag"].edges["t"],
                           equal_nan=True)


def test_integer_subject_table_matches_bundle_ids(tmp_path):
    lo, hi = _graph_bundles(tmp_path, seed=3)
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"subject_id": np.arange(len(lo.subject_ids)),      # 0..15 ↔ Subject000..
                          "age": rng.uniform(20, 60, len(lo.subject_ids))})
    res = run_nbs(
        lo, hi, LABEL, settings=NbsSettings(n_permutations=10, covariates=("age",)),
        results_root=tmp_path / "results", run_id="int_ids", covariates_table=table,
    )
    assert res.manifest["covariates"] == ["age"]
    assert res.manifest["per_block"]["ec_offdiag"]["n_components"] == 1


def test_threshold_t_setting_and_determinism(tmp_path):
    lo, hi = _graph_bundles(tmp_path, seed=4)
    kw = dict(results_root=tmp_path / "out")
    a = run_nbs(lo, hi, LABEL, run_id="a",
                settings=NbsSettings(threshold_t=4.0, threshold_p=None, n_permutations=30, seed=7), **kw)
    b = run_nbs(lo, hi, LABEL, run_id="b",
                settings=NbsSettings(threshold_t=4.0, threshold_p=None, n_permutations=30, seed=7), **kw)
    assert a.manifest["threshold_t"] == 4.0 and a.manifest["threshold_p"] is None
    pd.testing.assert_frame_equal(a.blocks["ec_offdiag"].components, b.blocks["ec_offdiag"].components)
    pd.testing.assert_frame_equal(a.blocks["ec_offdiag"].permnull, b.blocks["ec_offdiag"].permnull)


def test_bad_settings_raise_before_writing(tmp_path):
    lo, hi = _graph_bundles(tmp_path, seed=5)
    kw = dict(results_root=tmp_path / "results")
    with pytest.raises(NbsError, match="off-diagonal"):
        run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=5, blocks=("ec_self",)), **kw)
    with pytest.raises(NbsError, match="exactly one"):
        run_nbs(lo, hi, LABEL, settings=NbsSettings(threshold_t=3.0, threshold_p=0.01, n_permutations=5), **kw)
    with pytest.raises(ValueError, match="no covariates_table was given"):
        run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=5, covariates=("age",)), **kw)
    assert not (tmp_path / "results").exists()
