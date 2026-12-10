"""Interface ③ — classification block round-trip and schema enforcement (§3.5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.core.results import (
    CLASSIFICATION_ANALYSIS,
    CV_FOLD_COLUMNS,
    ClassificationBlockResults,
    ResultsError,
    read_results,
    write_results,
)


def _block():
    features = pd.DataFrame(
        {
            "roi_source": ["R1", "R1"],
            "roi_target": ["R2", "R3"],
            "is_diagonal": [False, False],
            "selection_frequency": [1.0, 0.5],
            "mean_coef": [0.25, np.nan],
        },
        index=pd.Index(["R1->R2", "R1->R3"], name="feature_id"),
    )
    cv_folds = pd.DataFrame(
        {c: [0, 1] for c in CV_FOLD_COLUMNS}
    ).astype(float)
    permnull = pd.DataFrame({"perm": [0, 1, 2], "bac": [0.5, 0.4, 0.55], "auc": [0.6, 0.5, 0.52]})
    return ClassificationBlockResults(cv_folds=cv_folds, permnull=permnull, features=features)


def _manifest():
    return {"analysis": CLASSIFICATION_ANALYSIS, "run_id": "clf_x", "design": "paired"}


def test_classification_artifact_round_trips(tmp_path):
    block = _block()
    write_results(tmp_path, "clf_x", _manifest(), {"ec_offdiag": block})
    res = read_results(tmp_path / "clf_x")

    assert res.manifest["schema_version"] == "1"
    assert res.manifest["analysis"] == CLASSIFICATION_ANALYSIS
    assert set(res.blocks) == {"ec_offdiag"}
    back = res.blocks["ec_offdiag"]
    assert isinstance(back, ClassificationBlockResults)

    pd.testing.assert_frame_equal(back.features, block.features)
    pd.testing.assert_frame_equal(back.permnull, block.permnull)
    pd.testing.assert_frame_equal(back.cv_folds, block.cv_folds)


def test_classification_files_present(tmp_path):
    write_results(tmp_path, "clf_x", _manifest(), {"ec_offdiag": _block()})
    d = tmp_path / "clf_x"
    for f in ("manifest.json", "features_ec_offdiag.parquet",
              "cv_folds_ec_offdiag.parquet", "permnull_ec_offdiag.parquet"):
        assert (d / f).is_file()


def test_missing_feature_column_rejected(tmp_path):
    block = _block()
    block.features = block.features.drop(columns=["mean_coef"])
    with pytest.raises(ResultsError, match="missing pinned columns"):
        write_results(tmp_path, "clf_x", _manifest(), {"ec_offdiag": block})


def test_missing_cv_fold_column_rejected(tmp_path):
    block = _block()
    block.cv_folds = block.cv_folds.drop(columns=["bac"])
    with pytest.raises(ResultsError, match="cv_folds_ec_offdiag: missing pinned columns"):
        write_results(tmp_path, "clf_x", _manifest(), {"ec_offdiag": block})


def test_wrong_permnull_columns_rejected(tmp_path):
    block = _block()
    block.permnull = block.permnull.rename(columns={"auc": "auroc"})
    with pytest.raises(ResultsError, match="permnull_ec_offdiag: columns must be"):
        write_results(tmp_path, "clf_x", _manifest(), {"ec_offdiag": block})
