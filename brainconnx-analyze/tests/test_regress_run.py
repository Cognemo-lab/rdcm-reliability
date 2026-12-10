"""End-to-end tests for the continuous-regression runner (interface ③ ``analysis="regression_continuous"``)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bcx_analyze.connectivity import (
    CovariateError,
    MotionWarning,
    RegressionSettings,
    group_bundle,
    load_roi_groups,
    load_roi_set,
    regression_dataset,
    run_regression,
)
from bcx_analyze.connectivity.viz import render_run
from bcx_analyze.core.regression import FamilyMember, RegressionError, family_correction, permutation_regression
from bcx_analyze.core.results import (
    PERMNULL_COLUMNS,
    REGRESSION_FAMILY_COLUMNS,
    REGRESSION_FEATURE_COLUMNS,
    RegressionBlockResults,
    read_results,
)
from test_plsc_run import LABEL, ROIS, _mats, _sym, _write_bundle

N = len(ROIS)
FAST = dict(n_permutations=99)


def _cohort(tmp_path, n=40, effect=1.0, seed=0, name="cohort", exclude_diag=()):
    """One cohort; EC R1->R2 (A[1, 0]), R3's self and FC R1<>R2 rise with the outcome; a confound
    ``age`` drives both the outcome and EC R2->R3. Returns (bundle, subject table)."""
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n)]
    age = rng.standard_normal(n)
    score = 10 + 3 * (0.7 * age + rng.standard_normal(n))
    zs = (score - score.mean()) / score.std()
    ec = rng.standard_normal((n, N, N))
    fc = _sym(rng.standard_normal((n, N, N)))
    ec[:, 1, 0] += effect * zs
    ec[:, 2, 2] += effect * zs
    ec[:, 2, 1] += 2.0 * age
    fc[:, 0, 1] += effect * zs
    fc[:, 1, 0] += effect * zs
    folder = tmp_path / name
    _write_bundle(folder, subs, _mats(rng, ec, fc))
    if exclude_diag:
        qc_path = folder / "export" / f"qc_metrics_{LABEL}.csv"
        qc = pd.read_csv(qc_path)
        qc.loc[qc.subject_id.isin(exclude_diag), "include_group_diag"] = False
        qc.to_csv(qc_path, index=False)
    table = pd.DataFrame({"subject_id": subs, "score": score, "age": age,
                          "sex": rng.integers(0, 2, n).astype(float),
                          "fd_mean": np.abs(rng.normal(0.2, 0.05, n))})
    return load_roi_set(folder, LABEL), table


def _settings(**kw):
    base = dict(outcome="score", blocks=("ec_offdiag", "ec_self", "fc"), **FAST)
    base.update(kw)
    return RegressionSettings(**base)


def _groups(tmp_path):
    gfile = tmp_path / "groups.csv"
    gfile.write_text("A\nA\nB\nB\n")
    return load_roi_groups(gfile, ROIS)


# --- end to end ----------------------------------------------------------------------------------

def test_end_to_end_tables_manifest_and_round_trip(tmp_path):
    bundle, table = _cohort(tmp_path)
    res = run_regression(bundle, LABEL, settings=_settings(covariates=("age",), motion_covariate=None),
                         results_root=tmp_path / "r", run_id="g1", subject_table=table,
                         covariates_table=table)
    assert set(res.blocks) == {"ec_offdiag", "ec_self", "fc"}
    for b, blk in res.blocks.items():
        assert isinstance(blk, RegressionBlockResults)
        assert set(REGRESSION_FEATURE_COLUMNS) <= set(blk.features.columns)
        assert list(blk.permnull.columns) == list(PERMNULL_COLUMNS) and len(blk.permnull) == 99
        assert (blk.features["df"] == 40 - 2 - 1).all() and (blk.features["n_used"] == 40).all()
        assert (blk.features["p_perm_fwer"] >= blk.features["p_perm"] - 1e-15).all()
    f = res.blocks["ec_offdiag"].features
    # 99 permutations: the floor is 1/100, which BH over 12 features lifts to 0.12
    assert f.loc["R1->R2", "partial_r"] > 0.5 and f.loc["R1->R2", "p_perm"] == pytest.approx(0.01)
    assert f.loc["R1->R2", "p_fdr"] < 0.05
    assert res.blocks["ec_self"].features.loc["R3->R3", "partial_r"] > 0.5
    # the age-driven edge is not an outcome effect once age is in the model
    assert abs(f.loc["R2->R3", "partial_r"]) < 0.4
    m = res.manifest
    assert m["analysis"] == "regression_continuous" and m["method"] == "freedman_lane"
    assert m["outcome"]["column"] == "score" and m["outcome"]["stats"]["n"] == 40
    assert m["outcome_reliability"] == "not measured" and "sqrt" in m["outcome_reliability_note"]
    assert m["n_permutations"] == 99 and m["seed"] == 0 and m["covariates"] == ["age"]
    assert m["confound_adjustment"] == "full_model_ols"
    assert m["motion_covariate"] is None and m["motion_adjusted"] is False and m["components"] is None
    assert m["per_block"]["fc"]["fc_deduplicated"] is True and m["per_block"]["ec_self"]["df"] == 37
    assert len({m["per_block"][b]["schedule_hash"] for b in m["blocks"]}) == 1      # one schedule
    assert m["families"] == {} and m["family_summary"] is None and res.families is None
    assert m["label"] == "cohort" and list(m["source_bundles"]) == ["cohort"]
    again = read_results(tmp_path / "r" / "g1")
    pd.testing.assert_frame_equal(again.blocks["fc"].features, res.blocks["fc"].features)
    json.loads((tmp_path / "r" / "g1" / "manifest.json").read_text())        # plain JSON


def test_partial_r_matches_the_arrays_and_pearson_without_covariates(tmp_path):
    bundle, table = _cohort(tmp_path)
    s = _settings(blocks=("ec_offdiag",))
    d = regression_dataset(bundle, "ec_offdiag", settings=s, subject_table=table)
    res = run_regression(bundle, LABEL, settings=s, results_root=tmp_path / "r", run_id="p",
                         subject_table=table)
    f = res.blocks["ec_offdiag"].features
    for j, fid in enumerate(d.dataset.feature_ids):
        assert f.loc[fid, "partial_r"] == pytest.approx(stats.pearsonr(d.x, d.dataset.X[:, j])[0], rel=1e-9)
        assert f.loc[fid, "b"] == pytest.approx(stats.linregress(d.x, d.dataset.X[:, j]).slope, rel=1e-9)
    np.testing.assert_allclose(d.dataset.X, bundle.matrices["ec"].loc[d.dataset.groups, d.dataset.feature_ids])


def test_listwise_drop_echo(tmp_path):
    bundle, table = _cohort(tmp_path)
    ids = bundle.subject_ids
    table = table[table.subject_id != ids[0]].copy()               # no table row
    table.loc[table.subject_id == ids[1], "score"] = np.nan         # missing outcome
    table.loc[table.subject_id == ids[2], "age"] = np.nan           # missing covariate
    table.loc[table.subject_id == ids[3], ["score", "age"]] = np.nan  # outcome wins
    res = run_regression(bundle, LABEL, settings=_settings(covariates=("age",)), results_root=tmp_path / "r",
                         run_id="d", subject_table=table, covariates_table=table)
    for b in res.manifest["blocks"]:
        dropped = res.manifest["per_block"][b]["dropped"]
        assert dropped["not_in_table"] == [ids[0]]
        assert dropped["missing_outcome"] == [ids[1], ids[3]]
        assert dropped["missing_covariate"] == {"age": [ids[2]]}
        assert dropped["n_dropped"] == 4 and dropped["n_retained"] == 36
        assert res.manifest["per_block"][b]["n_subjects"] == 36


def test_condition_keyed_table_matches_on_label(tmp_path):
    bundle, table = _cohort(tmp_path)
    other = table.assign(condition="placebo", score=np.nan)
    long = pd.concat([table.assign(condition="Drug"), other], ignore_index=True)
    s = _settings(blocks=("ec_offdiag",))
    res = run_regression(bundle, LABEL, settings=s, results_root=tmp_path / "r", run_id="c",
                         label="Drug", subject_table=long)
    ref = run_regression(bundle, LABEL, settings=s, results_root=tmp_path / "r", run_id="c0",
                         label="Drug", subject_table=table)
    pd.testing.assert_frame_equal(res.blocks["ec_offdiag"].features, ref.blocks["ec_offdiag"].features)
    assert res.manifest["label"] == "Drug" and list(res.manifest["source_bundles"]) == ["Drug"]
    with pytest.raises(ValueError, match="label='drug' is not one of them"):
        run_regression(bundle, LABEL, settings=s, results_root=tmp_path / "r", label="drug", subject_table=long)
    # integer ids auto-match (7 ↔ Subject007)
    ints = table.assign(subject_id=range(40))
    res_i = run_regression(bundle, LABEL, settings=s, results_root=tmp_path / "r", run_id="i",
                           subject_table=ints)
    pd.testing.assert_frame_equal(res_i.blocks["ec_offdiag"].features, ref.blocks["ec_offdiag"].features)


def test_fc_dedupe(tmp_path):
    bundle, table = _cohort(tmp_path)
    res = run_regression(bundle, LABEL, settings=_settings(blocks=("fc",)), results_root=tmp_path / "r",
                         run_id="f", subject_table=table)
    f = res.blocks["fc"].features
    assert len(f) == N * (N - 1) // 2 and all("<>" in i for i in f.index)
    assert "R1<>R2" in f.index and f.loc["R1<>R2", "partial_r"] > 0.5
    assert (f["roi_source"] != f["roi_target"]).all()


def test_grouped_bundle_blocks_and_families(tmp_path):
    bundle, table = _cohort(tmp_path)
    gb = group_bundle(bundle, _groups(tmp_path))
    fams = {"P1": {"ec_self_group": None},
            "P2": {"fc_within": ("A->A",), "ec_within": ("A->A", "B->B")}}
    s = RegressionSettings(outcome="score", components=("ec_offdiag", "ec_self", "fc"),
                           covariates=("age", "fd_mean"), motion_covariate="fd_mean",
                           families=fams, n_permutations=199, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MotionWarning)                 # motion set → no warning
        res = run_regression(gb, LABEL, settings=s, results_root=tmp_path / "r", run_id="grp",
                             subject_table=table, covariates_table=table)
    m = res.manifest
    assert m["blocks"] == ["ec_offdiag", "ec_within", "ec_self_group", "fc", "fc_within"]
    assert {b: m["per_block"][b]["n_features"] for b in m["blocks"]} == {
        "ec_offdiag": 2, "ec_within": 2, "ec_self_group": 2, "fc": 1, "fc_within": 2}
    assert m["components"] == ["ec_offdiag", "ec_self", "fc"] and m["motion_adjusted"] is True
    assert m["families"] == {"P1": {"ec_self_group": ["A->A", "B->B"]},
                             "P2": {"fc_within": ["A->A"], "ec_within": ["A->A", "B->B"]}}
    assert m["family_summary"]["P2"]["n_tests"] == 3 and m["family_summary"]["P1"]["n_tests"] == 2
    fam = res.families
    assert set(REGRESSION_FAMILY_COLUMNS) <= set(fam.table.columns)
    assert set(fam.nulls) == {"P1", "P2"} and len(fam.nulls["P2"]) == 199
    assert (Path(res.path) / "permnull_family_P2.parquet").is_file()
    # P1 = the whole ec_self_group block → its family p values equal the per-block ones
    p1 = fam.table[fam.table.family == "P1"].set_index("feature_id")
    blk = res.blocks["ec_self_group"].features
    np.testing.assert_allclose(p1["p_perm_fwer_family"], blk.loc[p1.index, "p_perm_fwer"])
    np.testing.assert_allclose(p1["p_perm_fdr_family"], blk.loc[p1.index, "p_perm_fdr"])
    np.testing.assert_allclose(fam.nulls["P1"]["max_abs_t"], res.blocks["ec_self_group"].permnull["max_abs_t"])
    # P2 recomputed by hand from the per-block arrays on the shared schedule
    p2 = fam.table[fam.table.family == "P2"]
    ds = {b: regression_dataset(gb, b, settings=s, subject_table=table, covariates_table=table)
          for b in ("fc_within", "ec_within")}
    assert ds["fc_within"].subject_ids == ds["ec_within"].subject_ids
    from bcx_analyze.core.regression import draw_schedule
    sched = draw_schedule(40, 199, 5)
    members = []
    for b, ids in (("fc_within", ["A->A"]), ("ec_within", ["A->A", "B->B"])):
        d = ds[b]
        idx = [list(d.dataset.feature_ids).index(i) for i in ids]
        r = permutation_regression(d.dataset.X, d.x, d.Z, schedule=sched, subsets={"f": idx})
        members.append(FamilyMember(b, r.t[idx], r.p_perm[idx], r.subset_max_null["f"], r.schedule_hash))
    hand = family_correction(members)
    np.testing.assert_allclose(p2["p_perm_fwer_family"], np.concatenate(hand.p_perm_fwer))
    np.testing.assert_allclose(p2["p_perm_fdr_family"], np.concatenate(hand.p_perm_fdr))
    np.testing.assert_allclose(fam.nulls["P2"]["max_abs_t"], hand.max_abs_t_null)
    again = read_results(res.path)
    pd.testing.assert_frame_equal(again.families.table, fam.table)


def test_family_validation(tmp_path):
    bundle, table = _cohort(tmp_path, exclude_diag=("Subject003",))
    gb = group_bundle(bundle, _groups(tmp_path))
    base = dict(outcome="score", blocks=("ec_within", "ec_self_group", "fc_within"), **FAST)
    kw = dict(results_root=tmp_path / "r", subject_table=table)
    with pytest.raises(ValueError, match="retain different subjects"):
        run_regression(gb, LABEL, settings=RegressionSettings(
            **base, families={"F": {"ec_within": None, "ec_self_group": None}}), **kw)
    with pytest.raises(ValueError, match="not analysed in this run"):
        run_regression(gb, LABEL, settings=RegressionSettings(**base, families={"F": {"ec_offdiag": None}}), **kw)
    with pytest.raises(ValueError, match=r"feature id\(s\) \['C->C'\]"):
        run_regression(gb, LABEL, settings=RegressionSettings(**base, families={"F": {"fc_within": ("C->C",)}}),
                       **kw)
    with pytest.raises(ValueError, match="not the string"):
        run_regression(gb, LABEL, settings=RegressionSettings(**base, families={"F": {"fc_within": "A->A"}}), **kw)
    with pytest.raises(ValueError, match="file"):
        run_regression(gb, LABEL, settings=RegressionSettings(**base, families={"a/b": {"fc_within": None}}), **kw)
    # same-subject blocks are fine
    res = run_regression(gb, LABEL, settings=RegressionSettings(
        **base, families={"F": {"ec_within": None, "fc_within": None}}), run_id="ok", **kw)
    assert len(res.families.table) == 4


# --- checks, motion, D3 -----------------------------------------------------------------------------

def test_motion_warning_and_motion_must_be_a_covariate(tmp_path):
    bundle, table = _cohort(tmp_path)
    with pytest.warns(MotionWarning, match="regression_continuous run 'mw'"):
        run_regression(bundle, LABEL, settings=_settings(blocks=("ec_self",)), results_root=tmp_path / "r",
                       run_id="mw", subject_table=table)
    with pytest.raises(ValueError, match="must also be a covariate"):
        run_regression(bundle, LABEL, settings=_settings(motion_covariate="fd_mean"),
                       results_root=tmp_path / "r", subject_table=table)


def test_d3_sidecar_bars_outcome_and_covariates(tmp_path):
    bundle, table = _cohort(tmp_path)
    path = tmp_path / "clustered.csv"
    table.to_csv(path, index=False)
    Path(str(path) + ".clustering.json").write_text(json.dumps({"run_id": "k", "barred": ["score", "sex"]}))
    with pytest.raises(CovariateError, match="barred"):
        run_regression(bundle, LABEL, settings=_settings(), results_root=tmp_path / "r", subject_table=path)
    t2 = table.assign(other=np.arange(40, dtype=float) ** 1.5)
    p2 = tmp_path / "clustered2.csv"
    t2.to_csv(p2, index=False)
    Path(str(p2) + ".clustering.json").write_text(json.dumps({"run_id": "k", "barred": ["sex"]}))
    with pytest.raises(CovariateError, match="barred"):
        run_regression(bundle, LABEL, settings=_settings(outcome="other", covariates=("sex",)),
                       results_root=tmp_path / "r", subject_table=p2, covariates_table=p2)


def test_outcome_and_settings_validation(tmp_path):
    bundle, table = _cohort(tmp_path)
    kw = dict(results_root=tmp_path / "r")
    with pytest.raises(ValueError, match="two-group contrast"):
        run_regression(bundle, LABEL, settings=_settings(outcome="sex"), subject_table=table, **kw)
    with pytest.raises(ValueError, match="constant"):
        run_regression(bundle, LABEL, settings=_settings(), subject_table=table.assign(score=2.0), **kw)
    with pytest.raises(CovariateError, match="non-numeric"):
        run_regression(bundle, LABEL, settings=_settings(), subject_table=table.assign(score="x"), **kw)
    with pytest.raises(ValueError, match="also a covariate"):
        run_regression(bundle, LABEL, settings=_settings(covariates=("score",)), subject_table=table,
                       covariates_table=table, **kw)
    with pytest.raises(RegressionError, match=r"block 'ec_offdiag'.*constant column\(s\) \['sex'\]"):
        run_regression(bundle, LABEL, settings=_settings(covariates=("age", "sex")),
                       subject_table=table, covariates_table=table.assign(sex=1.0), **kw)
    with pytest.raises(ValueError, match="outcome"):
        run_regression(bundle, LABEL, settings=RegressionSettings(), subject_table=table, **kw)
    with pytest.raises(ValueError, match="subject_table"):
        run_regression(bundle, LABEL, settings=_settings(), subject_table=None, **kw)
    with pytest.raises(ValueError, match="n_permutations"):
        run_regression(bundle, LABEL, settings=_settings(n_permutations=0), subject_table=table, **kw)
    with pytest.raises(TypeError, match="ONE RoiSetBundle"):
        run_regression((bundle, bundle), LABEL, settings=_settings(), subject_table=table, **kw)
    with pytest.raises(ValueError, match="no covariates_table"):
        run_regression(bundle, LABEL, settings=_settings(covariates=("age",)), subject_table=table, **kw)


# --- figures + FC–EC replay ---------------------------------------------------------------------------

def test_figures_render(tmp_path):
    bundle, table = _cohort(tmp_path)
    run_regression(bundle, LABEL, settings=_settings(), results_root=tmp_path / "r", run_id="fig",
                   subject_table=table)
    names = {p.name for p in render_run(tmp_path / "r" / "fig")}
    a = "regression_continuous"
    assert names == ({f"{a}__{b}__{f}.png" for b in ("ec_offdiag", "fc")
                      for f in ("matrix_t_fdr", "matrix_t_fwer", "reliability_effect", "null_max_abs_t")}
                     | {f"{a}__ec_self__{f}.png" for f in ("partial_r_bars", "reliability_effect",
                                                           "null_max_abs_t")})
    gb = group_bundle(bundle, _groups(tmp_path))
    run_regression(gb, LABEL, settings=RegressionSettings(
        outcome="score", components=("ec_offdiag", "ec_self", "fc"),
        families={"F": {"ec_within": None, "fc_within": None}}, **FAST),
        results_root=tmp_path / "r", run_id="gfig", subject_table=table)
    names = {p.name for p in render_run(tmp_path / "r" / "gfig")}
    assert f"{a}__ec_self_group__partial_r_bars.png" in names and f"{a}__fc_within__partial_r_bars.png" in names
    assert f"{a}__family_F__null_max_abs_t.png" in names and f"{a}__fc__matrix_t_fdr.png" in names


def test_fc_ec_comparison_replay(tmp_path):
    bundle, table = _cohort(tmp_path)
    res = run_regression(bundle, LABEL, settings=_settings(blocks=("ec_offdiag", "fc"), fc_ec_comparison=True),
                         results_root=tmp_path / "r", run_id="cmp", subject_table=table)
    assert res.manifest["fc_ec_comparison"] is True
    out = Path(res.path) / "fc_ec_comparison"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["analysis"] == "regression_continuous" and summary["primary_set"] == "perm_fdr"
    names = [p["name"] for p in summary["pairings"]]
    assert names == ["ec_offdiag__fc__directed", "ec_offdiag__fc__unique_pair"]
    directed = summary["pairings"][0]
    assert set(directed["agreement"]) == {"t", "partial_r"} and set(directed["overlap"]) == {"perm_fdr", "fwer"}
    assert directed["reliability"]["effect"] == "partial_r" and directed["n_rows"] == 2 * 6
    assert summary["blocks"]["fc"]["effect"] == "partial_r"
    assert (out / "ceiling__ec_offdiag__fc__directed.png").is_file()
    aligned = pd.read_parquet(out / "aligned__ec_offdiag__fc__directed.parquet")
    assert {"ec_partial_r", "fc_partial_r", "ec_p_perm_fdr", "fc_sig_perm_fdr", "joint"} <= set(aligned.columns)
    with pytest.raises(ValueError, match="fc_ec_comparison needs"):
        run_regression(bundle, LABEL, settings=_settings(blocks=("ec_self",), fc_ec_comparison=True),
                       results_root=tmp_path / "r", subject_table=table)
