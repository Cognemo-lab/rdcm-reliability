"""connectivity.cvregress_run — the ③ ``regression_cv`` artifact from derived features. Synthetic."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    CVRegressionSettings,
    MotionWarning,
    cv_dataset,
    run_cv_regression_features,
)
from bcx_analyze.connectivity._common import derived_dataset
from bcx_analyze.core.results import (
    CVREGRESSION_ANALYSIS,
    CVREGRESSION_TABLES,
    CVRegressionBlockResults,
)

FAST = dict(n_repeats=2, n_permutations=9)


def _study(n=40, p=120, seed=0):
    """Two derived blocks; ``out_a`` is predictable from ``ec`` through a latent source, ``out_b`` is
    noise; ``fd_mean`` is a covariate. Returns (features, halves, table)."""
    rng = np.random.default_rng(seed)
    ids = [f"P{i:03d}" for i in range(n)]
    u = rng.standard_normal(n)
    ec = 0.5 * np.outer(u, rng.standard_normal(p)) + rng.standard_normal((n, p))
    fc = rng.standard_normal((n, 30))
    features = {
        "ec": pd.DataFrame(ec, index=pd.Index(ids, name="subject_id"), columns=[f"e{j}" for j in range(p)]),
        "fc": pd.DataFrame(fc, index=pd.Index(ids, name="subject_id"), columns=[f"c{j}" for j in range(30)]),
    }
    halves = {b: tuple(f + 0.3 * rng.standard_normal(f.shape) for _ in range(2)) for b, f in features.items()}
    table = pd.DataFrame({"subject_id": ids, "out_a": u + 0.5 * rng.standard_normal(n),
                          "out_b": rng.standard_normal(n), "fd_mean": np.abs(rng.normal(0.2, 0.05, n)),
                          "age": rng.normal(30, 5, n)})
    return features, halves, table


def _run(tmp_path, features, halves, table, run_id="cv", root="r", **kw):
    settings = kw.pop("settings", CVRegressionSettings(outcomes=("out_a", "out_b"), **FAST))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MotionWarning)
        return run_cv_regression_features(
            features, halves=halves, settings=settings, subject_table=table,
            covariates_table=kw.pop("covariates_table", table if settings.covariates else None),
            definitions=kw.pop("definitions", {b: "a synthetic feature" for b in features}),
            results_root=tmp_path / root, run_id=run_id, **kw)


def test_write_read_round_trip(tmp_path):
    features, halves, table = _study()
    res = _run(tmp_path, features, halves, table)
    assert res.manifest["analysis"] == CVREGRESSION_ANALYSIS == "regression_cv"
    assert set(res.blocks) == {"ec", "fc"}
    for b, n_feat in (("ec", 120), ("fc", 30)):
        blk = res.blocks[b]
        assert isinstance(blk, CVRegressionBlockResults)
        for table_name, cols in CVREGRESSION_TABLES.items():
            assert (res.path / f"{table_name}_{b}.parquet").is_file()
            assert list(getattr(blk, table_name).columns) == list(cols)
        assert len(blk.cv_metrics) == 2 * 2 and len(blk.cv_summary) == 2
        assert len(blk.cv_folds) == 2 * 2 * 5 and len(blk.permnull) == 2 * 9
        assert len(blk.features) == 2 * n_feat and blk.features["reliability_icc_c"].notna().all()
        assert len(blk.predictions) == 2 * 2 * 40
        assert set(blk.predictions["subject_id"]) == set(features[b].index)
        assert (blk.features["selection_frequency"] == 1).all()
    s = res.blocks["ec"].cv_summary.set_index("outcome")
    assert s.loc["out_a", "r2_mean"] > 0.3 and s.loc["out_a", "p_perm"] == pytest.approx(0.1)
    assert (s["p_perm_family"] >= s["p_perm"]).all()
    man = res.manifest
    assert man["code"]["package"] == "brainconnx-analyze" and man["derived_features"] is True
    assert man["family"] == ["out_a", "out_b"] and man["outcomes"]["columns"] == ["out_a", "out_b"]
    assert len(man["seeds"]["fold_seeds"]) == 2 and man["seeds"]["permutation_seed"] == 0
    assert man["summary"]["ec"]["out_a"]["r2_mean"] == pytest.approx(s.loc["out_a", "r2_mean"])
    pb = man["per_block"]["ec"]
    assert pb["n_subjects"] == 40 and pb["dropped"]["n_dropped"] == 0 and len(pb["retained"]) == 40
    assert np.array(pb["chosen"]["out_a"]["alpha"]).shape == (2, 5)
    assert pb["chosen"]["out_a"]["top_k"] == [[None] * 5] * 2
    assert sum(pb["chosen_counts"]["out_a"]["alpha"].values()) == 10
    assert pb["schedule_hash"] == man["per_block"]["fc"]["schedule_hash"]      # same people → one schedule
    assert man["schedule"]["n_distinct_subject_lists"] == 1
    assert man["covariates"] == [] and man["confound_adjustment"] is None and man["adjust_outcome"] is False
    assert man["permutation_null"] == "raw outcome rows permuted"
    for k in ("exclusion_report", "ec_symmetry", "source_bundles"):
        assert man[k] is None


def test_same_seed_is_byte_identical_and_another_seed_moves_the_folds(tmp_path):
    features, halves, table = _study()
    s = CVRegressionSettings(outcomes=("out_a", "out_b"), covariates=("fd_mean",), motion_covariate="fd_mean",
                             screening="univariate", top_k_grid=(10, None), **FAST)
    a = _run(tmp_path, features, halves, table, run_id="same", root="a", settings=s)
    b = _run(tmp_path, features, halves, table, run_id="same", root="b", settings=s)
    for fp in sorted(a.path.glob("*.parquet")):
        assert fp.read_bytes() == (b.path / fp.name).read_bytes(), fp.name
    ma, mb = (json.loads((r.path / "manifest.json").read_text()) for r in (a, b))
    for m in (ma, mb):                       # bar the timestamp and the measured run time
        m.pop("created")
        for pb in m["per_block"].values():
            pb.pop("runtime_s")
    assert ma == mb
    c = _run(tmp_path, features, halves, table, run_id="other", root="c",
             settings=CVRegressionSettings(**{**s.__dict__, "seed": 1}))
    assert c.manifest["seeds"]["fold_seeds"] != a.manifest["seeds"]["fold_seeds"]
    fa, fc = (r.blocks["ec"].predictions for r in (a, c))
    assert not fa[["subject_id", "repeat", "fold_id"]].equals(fc[["subject_id", "repeat", "fold_id"]])


def test_covariates_motion_and_adjust_outcome_are_recorded(tmp_path):
    features, halves, table = _study()
    s = CVRegressionSettings(outcomes=("out_a",), covariates=("fd_mean", "age"), motion_covariate="fd_mean",
                             adjust_outcome=True, **FAST)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MotionWarning)          # motion set → no warning
        res = _run(tmp_path, {"ec": features["ec"]}, {"ec": None}, table, settings=s)
    man = res.manifest
    assert man["confound_adjustment"] == man["outcome_adjustment"] == "ols_residualization_in_fold"
    assert man["permutation_null"].startswith("freedman_lane")
    assert man["motion_covariate"] == "fd_mean" and man["motion_adjusted"] is True
    assert man["family"] is None and man["per_block"]["ec"]["n_confounds"] == 2
    assert res.blocks["ec"].features["reliability_icc_c"].isna().all()
    with pytest.warns(MotionWarning):
        run_cv_regression_features({"ec": features["ec"]}, halves={"ec": None},
                                   settings=CVRegressionSettings(outcomes=("out_a",), **FAST),
                                   subject_table=table, definitions={"ec": "x"},
                                   results_root=tmp_path / "w", run_id="w")


def test_listwise_drop_on_any_outcome(tmp_path):
    features, halves, table = _study()
    t = table.copy()
    t.loc[3, "out_a"] = np.nan
    t.loc[5, "out_b"] = np.nan
    t.loc[7, "fd_mean"] = np.nan
    t = t.drop(index=11).reset_index(drop=True)
    s = CVRegressionSettings(outcomes=("out_a", "out_b"), covariates=("fd_mean",), motion_covariate="fd_mean",
                             **FAST)
    res = _run(tmp_path, {"ec": features["ec"]}, {"ec": halves["ec"]}, t, settings=s)
    dr = res.manifest["per_block"]["ec"]["dropped"]
    assert dr["n_dropped"] == 4 and dr["n_retained"] == 36
    assert len(dr["not_in_table"]) == 1 and len(dr["missing_outcome"]) == 2
    assert {k: len(v) for k, v in dr["missing_outcome_by_column"].items()} == {"out_a": 1, "out_b": 1}
    assert {k: len(v) for k, v in dr["missing_covariate"].items()} == {"fd_mean": 1}
    retained = res.manifest["per_block"]["ec"]["retained"]
    assert len(retained) == 36 and set(res.blocks["ec"].predictions["subject_id"]) == set(retained)
    ds = derived_dataset("ec", features["ec"], halves["ec"], None, "cohort")
    d = cv_dataset(ds, "ec", settings=s, subject_table=t, covariates_table=t)
    assert d.subject_ids == retained and d.Y.shape == (36, 2) and d.dataset.confounds.shape == (36, 1)


def test_reliability_screening_needs_halves(tmp_path):
    features, halves, table = _study()
    s = CVRegressionSettings(outcomes=("out_a",), screening="reliability", top_k_grid=(20, None), **FAST)
    res = _run(tmp_path, {"ec": features["ec"]}, {"ec": halves["ec"]}, table, settings=s)
    assert res.manifest["screening_reliability_criterion"] == "sem_rel"   # the default from 0.1.0
    assert set(res.blocks["ec"].cv_folds["n_selected"]) <= {20, 120}
    with pytest.raises(ValueError, match="needs split halves"):
        _run(tmp_path, {"ec": features["ec"]}, {"ec": None}, table, settings=s, run_id="x")


def test_long_format_input_is_refused(tmp_path):
    features, halves, table = _study()
    long = pd.concat([features["fc"], features["fc"] + 0.1])          # every person twice
    with pytest.raises(ValueError, match="one row per subject"):
        _run(tmp_path, {"fc": long}, {"fc": None}, table)


@pytest.mark.parametrize("kw, match", [
    (dict(outcomes=()), "non-empty tuple"),
    (dict(outcomes="out_a"), "non-empty tuple"),
    (dict(outcomes=("out_a", "out_a")), "duplicates"),
    (dict(outcomes=("out_a", "fd_mean"), covariates=("fd_mean",)), "also covariates"),
    (dict(outcomes=("out_a",), adjust_outcome=True), "needs settings.covariates"),
    (dict(outcomes=("out_a",), n_permutations=0), "n_permutations"),
])
def test_bad_settings_are_refused(tmp_path, kw, match):
    features, halves, table = _study()
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, features, halves, table, settings=CVRegressionSettings(**{"n_repeats": 2, **kw}))


def test_g1_outcome_checks_apply(tmp_path):
    features, halves, table = _study()
    t = table.assign(binary=np.arange(40) % 2)
    with pytest.raises(ValueError, match="only two values"):
        _run(tmp_path, features, halves, t, settings=CVRegressionSettings(outcomes=("binary",), **FAST))
    with pytest.raises(ValueError, match="not finite"):
        f = features["fc"].copy()
        f.iloc[0, 0] = np.nan
        _run(tmp_path, {"fc": f}, {"fc": None}, table)
