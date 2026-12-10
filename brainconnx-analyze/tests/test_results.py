"""Tests for the interface-③ results writer/reader (core), synthetic tables."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import bcx_analyze
import bcx_analyze.core.results as results_mod
from bcx_analyze.core.provenance import code_provenance
from bcx_analyze.core.results import (
    CVREGRESSION_ANALYSIS,
    CVREGRESSION_TABLES,
    FEATURE_COLUMNS,
    PERMNULL_COLUMNS,
    BlockResults,
    CVRegressionBlockResults,
    ResultsError,
    read_results,
    write_results,
)


def _features(feature_ids):
    n = len(feature_ids)
    rng = np.random.default_rng(0)
    data = {c: rng.standard_normal(n) for c in FEATURE_COLUMNS}
    data["roi_source"] = [f"R{i}" for i in range(n)]
    data["roi_target"] = [f"R{i + 1}" for i in range(n)]
    data["is_diagonal"] = [False] * n
    data["n_used"] = [20] * n
    return pd.DataFrame(data, index=pd.Index(feature_ids, name="feature_id"))[list(FEATURE_COLUMNS)]


def _permnull(n_perm):
    return pd.DataFrame({
        "perm": np.arange(n_perm),
        "max_abs_t": np.linspace(0, 5, n_perm),
    })


def _blocks():
    return {
        "ec_offdiag": BlockResults(_features(["R0->R1", "R1->R2"]), _permnull(50)),
        "fc": BlockResults(_features(["R0->R1", "R1->R2"]), _permnull(50)),
    }


def cv_block(rois=("R0", "R1", "R2", "R3"), *, within=False, outcomes=("out_a", "out_b"), n_repeats=3,
             n_people=10, n_perm=19, seed=0) -> CVRegressionBlockResults:
    """A synthetic ``regression_cv`` block (§3.13): every pinned column, plausible values, plain-column tables.

    Features are the directed edges of ``rois`` (or, ``within=True``, one self-connection per ROI);
    ``y_pred`` tracks ``y_target`` so a predicted-vs-observed figure has a visible trend."""
    rng = np.random.default_rng(seed)
    if within:
        edges = [(r, r) for r in rois]
    else:
        edges = [(s, t) for s in rois for t in rois if s != t]
    fids = [f"{s}->{t}" for s, t in edges]
    people = [f"P{i:02d}" for i in range(n_people)]
    metrics, summary, folds, null, feats, preds = [], [], [], [], [], []
    for k, out in enumerate(outcomes):
        r2 = 0.4 - 0.5 * k + 0.05 * rng.standard_normal(n_repeats)
        for rep in range(n_repeats):
            metrics.append({"outcome": out, "repeat": rep, "n": n_people, "r2": r2[rep],
                            "r": np.sqrt(max(r2[rep], 0.01)), "mae": 0.8})
            for f in range(2):
                folds.append({"outcome": out, "repeat": rep, "fold_id": f, "n_train": n_people // 2,
                              "n_test": n_people - n_people // 2, "chosen_alpha": 1.0, "chosen_top_k": None,
                              "n_selected": len(fids), "penalty": 3.0, "inner_mse": 1.0})
            y = rng.standard_normal(n_people)
            for i, pid in enumerate(people):
                preds.append({"subject_id": pid, "outcome": out, "repeat": rep, "fold_id": i % 2,
                              "y_target": y[i], "y_pred": (0.6 - 0.6 * k) * y[i] + 0.4 * rng.standard_normal(),
                              "y_train_mean": 0.0})
        nul = 0.1 * rng.standard_normal(n_perm) - 0.2
        null += [{"perm": j, "outcome": out, "r2_mean": v} for j, v in enumerate(nul)]
        summary.append({"outcome": out, "n_repeats": n_repeats, "r2_mean": float(r2.mean()),
                        "r2_sd": float(r2.std(ddof=1)), "r_mean": 0.5 - 0.4 * k, "mae_mean": 0.8,
                        "p_perm": 0.05 + 0.5 * k, "p_perm_family": 0.1 + 0.5 * k})
        pattern = rng.standard_normal(len(fids))
        freq = rng.uniform(0, 1, len(fids))
        freq[0] = 0.0                                                   # one feature never selected
        for (s, t), fid, h, q in zip(edges, fids, pattern, freq):
            feats.append({"feature_id": fid, "outcome": out, "roi_source": s, "roi_target": t,
                          "is_diagonal": s == t, "mean_weight": 0.1 * h, "haufe_pattern": h,
                          "selection_frequency": q, "reliability_icc_c": rng.uniform(0, 1)})
    frames = {"cv_metrics": metrics, "cv_summary": summary, "cv_folds": folds, "permnull": null,
              "features": feats, "predictions": preds}
    return CVRegressionBlockResults(**{k: pd.DataFrame(v, columns=list(CVREGRESSION_TABLES[k]))
                                       for k, v in frames.items()})


def test_round_trip(tmp_path):
    manifest = {"analysis": "mass_univariate_2group", "run_id": "run01",
                "design": "paired", "test": "paired_t"}
    path = write_results(tmp_path / "results", "run01", manifest, _blocks())

    assert (path / "manifest.json").is_file()
    for block in ("ec_offdiag", "fc"):
        assert (path / f"features_{block}.parquet").is_file()
        assert (path / f"permnull_{block}.parquet").is_file()

    res = read_results(path)
    assert res.run_id == "run01"
    assert res.manifest["schema_version"] == "1"          # stamped on write
    assert res.manifest["design"] == "paired"
    assert set(res.blocks) == {"ec_offdiag", "fc"}

    ec = res.blocks["ec_offdiag"].features
    assert ec.index.name == "feature_id"
    assert list(ec.columns) == list(FEATURE_COLUMNS)
    assert list(ec.index) == ["R0->R1", "R1->R2"]
    assert list(res.blocks["ec_offdiag"].permnull.columns) == list(PERMNULL_COLUMNS)


def test_values_survive_round_trip(tmp_path):
    blocks = _blocks()
    path = write_results(tmp_path / "r", "run01", {"run_id": "run01"}, blocks)
    res = read_results(path)
    pd.testing.assert_frame_equal(
        res.blocks["ec_offdiag"].features,
        blocks["ec_offdiag"].features,
        check_like=False,
    )


def test_missing_pinned_column_rejected(tmp_path):
    feats = _features(["R0->R1"]).drop(columns=["p_perm_fwer"])
    blocks = {"ec_offdiag": BlockResults(feats, _permnull(10))}
    with pytest.raises(ResultsError, match="missing pinned columns"):
        write_results(tmp_path / "r", "run01", {}, blocks)


def test_bad_permnull_columns_rejected(tmp_path):
    bad = pd.DataFrame({"perm": [0, 1], "max_t": [1.0, 2.0]})
    blocks = {"ec_offdiag": BlockResults(_features(["R0->R1"]), bad)}
    with pytest.raises(ResultsError, match="permnull"):
        write_results(tmp_path / "r", "run01", {}, blocks)


def test_read_missing_manifest_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ResultsError, match="no manifest"):
        read_results(tmp_path / "empty")


# --- code provenance (D34) -------------------------------------------------------

def test_every_manifest_records_the_code(tmp_path):
    path = write_results(tmp_path / "r", "run01", {"analysis": "mass_univariate_2group"}, _blocks())
    code = json.loads((path / "manifest.json").read_text())["code"]
    assert code == code_provenance()                                  # the same dict, nothing reshaped
    assert set(code) == {"package", "version", "commit", "dirty", "source"}
    assert code["package"] == "brainconnx-analyze" and code["version"] == bcx_analyze.__version__
    assert read_results(path).manifest["code"] == code


def test_code_is_stamped_from_code_provenance(tmp_path, monkeypatch):
    planted = {"package": "brainconnx-analyze", "version": "9.9.9", "commit": "f" * 40, "dirty": True, "source": "git"}
    monkeypatch.setattr(results_mod, "code_provenance", lambda: planted)
    path = write_results(tmp_path / "r", "run01", {}, _blocks())
    assert read_results(path).manifest["code"] == planted


def test_caller_supplied_code_key_is_an_error(tmp_path):
    with pytest.raises(ResultsError, match="'code' is stamped by write_results"):
        write_results(tmp_path / "r", "run01", {"code": "mine"}, _blocks())
    assert not (tmp_path / "r").exists()                              # refused before anything is written


def test_old_artifact_without_code_reads_unchanged(tmp_path):
    path = write_results(tmp_path / "r", "run01", {"analysis": "mass_univariate_2group", "run_id": "run01"},
                         _blocks())
    old = json.loads((path / "manifest.json").read_text())
    del old["code"]                                                   # as written before the code key existed
    (path / "manifest.json").write_text(json.dumps(old, indent=2))
    res = read_results(path)
    assert res.manifest == old and "code" not in res.manifest
    assert res.run_id == "run01" and set(res.blocks) == {"ec_offdiag", "fc"}


def test_old_manifest_with_the_old_package_name_reads_unchanged(tmp_path):
    """Runs written before the package was renamed say ``"package": "ec-analysis"``: read_results never
    interprets the code key, so they read exactly as written."""
    path = write_results(tmp_path / "r", "run01", {"analysis": "mass_univariate_2group", "run_id": "run01"},
                         _blocks())
    old = json.loads((path / "manifest.json").read_text())
    old["code"] = {**old["code"], "package": "ec-analysis"}
    (path / "manifest.json").write_text(json.dumps(old, indent=2))
    res = read_results(path)
    assert res.manifest == old and res.manifest["code"]["package"] == "ec-analysis"
    assert set(res.blocks) == {"ec_offdiag", "fc"}


def test_cv_regression_block_round_trips(tmp_path):
    """An in-memory CVRegressionBlockResults equals its read-back, table by table (§3.13)."""
    blocks = {"ec": cv_block(), "ec_self": cv_block(within=True, outcomes=("out_a",))}
    path = write_results(tmp_path / "r", "cv01", {"analysis": CVREGRESSION_ANALYSIS, "run_id": "cv01"}, blocks)
    res = read_results(path)
    assert set(res.blocks) == set(blocks)
    for name, block in blocks.items():
        got = res.blocks[name]
        assert isinstance(got, CVRegressionBlockResults)
        for table in CVREGRESSION_TABLES:
            pd.testing.assert_frame_equal(getattr(got, table), getattr(block, table))
