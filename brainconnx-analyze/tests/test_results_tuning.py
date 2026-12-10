"""Interface ③ — tuning block round-trip and schema enforcement (D27)."""

from __future__ import annotations

import pandas as pd
import pytest

from bcx_analyze.core.results import (
    CLASSIFICATION_ANALYSIS,
    NBS_ANALYSIS,
    TUNING_ANALYSIS,
    ResultsError,
    TuningBlockResults,
    read_results,
    write_results,
)
from bcx_analyze.core.tuning import NESTED_FOLD_COLUMNS, SWEEP_COLUMNS


def _block():
    sweep = pd.DataFrame({c: [1.0, 2.0] for c in SWEEP_COLUMNS})
    nested = pd.DataFrame({c: [0.0, 1.0, 2.0] for c in NESTED_FOLD_COLUMNS})
    return TuningBlockResults(sweep=sweep, nested_folds=nested)


def _manifest():
    return {"analysis": TUNING_ANALYSIS, "run_id": "tune_x", "design": "paired"}


def test_tuning_artifact_round_trips(tmp_path):
    block = _block()
    write_results(tmp_path, "tune_x", _manifest(), {"ec_offdiag": block, "fc": _block()})
    res = read_results(tmp_path / "tune_x")
    assert res.manifest["schema_version"] == "1"
    assert res.manifest["analysis"] == TUNING_ANALYSIS
    assert set(res.blocks) == {"ec_offdiag", "fc"}
    back = res.blocks["ec_offdiag"]
    assert isinstance(back, TuningBlockResults)
    pd.testing.assert_frame_equal(back.sweep, block.sweep)
    pd.testing.assert_frame_equal(back.nested_folds, block.nested_folds)


def test_tuning_files_present_and_nothing_else(tmp_path):
    write_results(tmp_path, "tune_x", _manifest(), {"ec_offdiag": _block()})
    d = tmp_path / "tune_x"
    assert sorted(p.name for p in d.iterdir()) == [
        "manifest.json", "nested_folds_ec_offdiag.parquet", "sweep_ec_offdiag.parquet",
    ]


def test_missing_sweep_column_rejected(tmp_path):
    block = _block()
    block.sweep = block.sweep.drop(columns=["bac_fold_sd"])
    with pytest.raises(ResultsError, match="sweep_ec_offdiag: missing pinned columns"):
        write_results(tmp_path, "tune_x", _manifest(), {"ec_offdiag": block})


def test_missing_nested_fold_column_rejected(tmp_path):
    block = _block()
    block.nested_folds = block.nested_folds.drop(columns=["chosen_top_k"])
    with pytest.raises(ResultsError, match="nested_folds_ec_offdiag: missing pinned columns"):
        write_results(tmp_path, "tune_x", _manifest(), {"ec_offdiag": block})


def test_missing_nested_file_rejected_on_read(tmp_path):
    write_results(tmp_path, "tune_x", _manifest(), {"ec_offdiag": _block()})
    (tmp_path / "tune_x" / "nested_folds_ec_offdiag.parquet").unlink()
    with pytest.raises(ResultsError, match="nested_folds_ec_offdiag missing"):
        read_results(tmp_path / "tune_x")


def test_read_dispatch_does_not_capture_other_analyses(tmp_path):
    # A tuning-shaped directory under another analysis label is not read as tuning.
    for label in (CLASSIFICATION_ANALYSIS, NBS_ANALYSIS, "mass_univariate_2group"):
        d = tmp_path / label
        write_results(d, "r", {"analysis": label, "run_id": "r"}, {})
        assert read_results(d / "r").blocks == {}
