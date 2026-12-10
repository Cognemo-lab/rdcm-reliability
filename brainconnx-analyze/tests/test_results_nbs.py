"""Interface ③ — NBS block round-trip and schema enforcement (§3.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.core.results import (
    NBS_ANALYSIS,
    NBS_COMPONENT_COLUMNS,
    NBS_EDGE_COLUMNS,
    NBS_PERMNULL_COLUMNS,
    BlockResults,
    ClassificationBlockResults,
    NbsBlockResults,
    ResultsError,
    read_results,
    write_results,
)
from test_results import _blocks as _massuniv_blocks
from test_results_classification import _block as _classification_block


def _block():
    components = pd.DataFrame({
        "component_id": np.array([0, 1], dtype=np.int64),
        "n_edges": np.array([3, 2], dtype=np.int64),
        "n_nodes": np.array([3, 3], dtype=np.int64),
        "extent": [2.0, 2.0],
        "intensity": [12.0, 8.5],
        "statistic": [2.0, 2.0],
        "p_fwer": [0.02, 0.4],
    })
    permnull = pd.DataFrame({"perm": np.arange(4), "max_stat": [0.0, 1.0, 2.0, 1.0]})
    edges = pd.DataFrame(
        {
            "roi_source": ["R1", "R1", "R2"],
            "roi_target": ["R2", "R3", "R1"],
            "t": [5.0, np.nan, -4.0],
            "suprathreshold": [True, False, True],
            "component_id": np.array([0, -1, 0], dtype=np.int64),
        },
        index=pd.Index(["R1->R2", "R1->R3", "R2->R1"], name="feature_id"),
    )
    return NbsBlockResults(components=components, permnull=permnull, edges=edges)


def _manifest():
    return {"analysis": NBS_ANALYSIS, "run_id": "nbs_x", "design": "paired"}


def test_nbs_artifact_round_trips(tmp_path):
    block = _block()
    write_results(tmp_path, "nbs_x", _manifest(), {"ec_offdiag": block, "fc": _block()})
    res = read_results(tmp_path / "nbs_x")

    assert res.manifest["schema_version"] == "1"
    assert res.manifest["analysis"] == NBS_ANALYSIS
    assert set(res.blocks) == {"ec_offdiag", "fc"}
    back = res.blocks["ec_offdiag"]
    assert isinstance(back, NbsBlockResults)
    pd.testing.assert_frame_equal(back.components, block.components)
    pd.testing.assert_frame_equal(back.permnull, block.permnull)
    pd.testing.assert_frame_equal(back.edges, block.edges)
    assert list(back.components.columns) == list(NBS_COMPONENT_COLUMNS)
    assert list(back.permnull.columns) == list(NBS_PERMNULL_COLUMNS)
    assert list(back.edges.columns) == list(NBS_EDGE_COLUMNS)
    assert back.edges.index.name == "feature_id"


def test_nbs_files_present(tmp_path):
    write_results(tmp_path, "nbs_x", _manifest(), {"ec_offdiag": _block()})
    d = tmp_path / "nbs_x"
    for f in ("manifest.json", "components_ec_offdiag.parquet",
              "permnull_ec_offdiag.parquet", "edges_ec_offdiag.parquet"):
        assert (d / f).is_file()
    assert not (d / "features_ec_offdiag.parquet").exists()


def test_missing_component_column_rejected(tmp_path):
    block = _block()
    block.components = block.components.drop(columns=["p_fwer"])
    with pytest.raises(ResultsError, match="components_ec_offdiag: missing pinned columns"):
        write_results(tmp_path, "nbs_x", _manifest(), {"ec_offdiag": block})


def test_missing_edge_column_rejected(tmp_path):
    block = _block()
    block.edges = block.edges.drop(columns=["component_id"])
    with pytest.raises(ResultsError, match="edges_ec_offdiag: missing pinned columns"):
        write_results(tmp_path, "nbs_x", _manifest(), {"ec_offdiag": block})


def test_wrong_permnull_columns_rejected(tmp_path):
    block = _block()
    block.permnull = block.permnull.rename(columns={"max_stat": "max_abs_t"})
    with pytest.raises(ResultsError, match="permnull_ec_offdiag: columns must be"):
        write_results(tmp_path, "nbs_x", _manifest(), {"ec_offdiag": block})


def test_read_missing_sidecar_raises(tmp_path):
    write_results(tmp_path, "nbs_x", _manifest(), {"ec_offdiag": _block()})
    (tmp_path / "nbs_x" / "edges_ec_offdiag.parquet").unlink()
    with pytest.raises(ResultsError, match="edges_ec_offdiag missing"):
        read_results(tmp_path / "nbs_x")


def test_other_block_types_unaffected(tmp_path):
    # mass-univariate and classification artifacts still dispatch to their own types
    write_results(tmp_path, "mu", {"analysis": "mass_univariate_2group", "run_id": "mu"},
                  _massuniv_blocks())
    write_results(tmp_path, "clf", {"analysis": "classification_2group", "run_id": "clf"},
                  {"ec_offdiag": _classification_block()})
    assert isinstance(read_results(tmp_path / "mu").blocks["ec_offdiag"], BlockResults)
    assert isinstance(read_results(tmp_path / "clf").blocks["ec_offdiag"],
                      ClassificationBlockResults)
