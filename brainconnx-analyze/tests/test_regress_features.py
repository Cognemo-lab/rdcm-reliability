"""Tests for ``regress_run.run_regression_features``: the ③ regression artifact from derived features."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    MotionWarning,
    RegressionSettings,
    group_bundle,
    regression_dataset,
    retained_subjects,
    run_regression,
    run_regression_features,
)
from bcx_analyze.connectivity.features import assemble_one_group
from bcx_analyze.connectivity.plsc_run import dedupe_symmetric
from bcx_analyze.connectivity.regress_run import DERIVED_NULL_KEYS
from bcx_analyze.core.regression import FamilyMember, draw_schedule, family_correction, permutation_regression
from test_plsc_run import LABEL
from test_regress_run import _cohort, _groups

FAST = dict(n_permutations=99)
COVS = ("age", "sex")


def _settings(**kw):
    base = dict(outcome="score", covariates=COVS, motion_covariate=None, **FAST)
    base.update(kw)
    return RegressionSettings(**base)


def _gappy(table):
    """The table with a missing outcome, a missing covariate and one subject absent (every drop reason)."""
    t = table.copy()
    t.loc[3, "score"] = np.nan
    t.loc[5, "age"] = np.nan
    t.loc[7, ["age", "sex"]] = np.nan
    return t.drop(index=11).reset_index(drop=True)


def _block_frames(bundle, block):
    """A bundle block's rows BEFORE the listwise drop, in the bundle form the runner takes."""
    ds, _ = assemble_one_group(bundle, block, label="cohort")
    if block == "fc":
        ds = dedupe_symmetric(ds, bundle.meta["roi_names"], what=block)
    ids = [str(s) for s in ds.groups]
    cols = [str(f) for f in ds.feature_ids]

    def frame(a):
        return pd.DataFrame(a, index=pd.Index(ids, name="subject_id"), columns=cols)

    return frame(ds.X), (frame(ds.aux["half1"]), frame(ds.aux["half2"])), ds.feature_meta


def _derived_twin(bundle, blocks):
    features, halves, meta = {}, {}, {}
    for b in blocks:
        features[b], halves[b], meta[b] = _block_frames(bundle, b)
    return features, halves, meta


def _run_features(tmp_path, features, halves, table, run_id="d", **kw):
    settings = kw.pop("settings", _settings())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MotionWarning)
        return run_regression_features(features, halves=halves, settings=settings, subject_table=table,
                                       covariates_table=table, results_root=tmp_path / "r", run_id=run_id,
                                       definitions=kw.pop("definitions", {b: "a test feature" for b in features}),
                                       **kw)


def _run_bundle(tmp_path, bundle, table, settings, run_id="b"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MotionWarning)
        return run_regression(bundle, LABEL, settings=settings, results_root=tmp_path / "r", run_id=run_id,
                              subject_table=table, covariates_table=table)


# --- (a) + (b): a derived block that IS a bundle block --------------------------------------------------

def test_bundle_blocks_as_derived_features_are_bit_identical(tmp_path):
    bundle, table = _cohort(tmp_path)
    table = _gappy(table)
    blocks = ("ec_offdiag", "fc")
    fams = {"mix": {"ec_offdiag": ("R1->R2", "R2->R3"), "fc": None}, "one": {"fc": ("R1<>R2",)}}
    ref = _run_bundle(tmp_path, bundle, table, _settings(blocks=blocks, families=fams))
    features, halves, meta = _derived_twin(bundle, blocks)
    got = _run_features(tmp_path, features, halves, table, feature_meta=meta, settings=_settings(families=fams))
    for b in blocks:                                  # bit for bit: the same arrays through the same code
        pd.testing.assert_frame_equal(got.blocks[b].features, ref.blocks[b].features, check_exact=True)
        pd.testing.assert_frame_equal(got.blocks[b].permnull, ref.blocks[b].permnull, check_exact=True)
        pr, pg = ref.manifest["per_block"][b], got.manifest["per_block"][b]
        assert pg["dropped"] == pr["dropped"] and pg["retained"] == pr["retained"]          # (b)
        assert pg["schedule_hash"] == pr["schedule_hash"] and pg["outcome"] == pr["outcome"]
        dr = pr["dropped"]                            # every reason is exercised
        assert dr["n_dropped"] == 4 and len(dr["not_in_table"]) == len(dr["missing_outcome"]) == 1
        assert {k: len(v) for k, v in dr["missing_covariate"].items()} == {"age": 2, "sex": 1}
    pd.testing.assert_frame_equal(got.families.table, ref.families.table, check_exact=True)
    for name in fams:
        pd.testing.assert_frame_equal(got.families.nulls[name], ref.families.nulls[name], check_exact=True)
    assert got.manifest["families"] == ref.manifest["families"]
    assert got.manifest["family_summary"] == ref.manifest["family_summary"]
    assert got.manifest["outcome"] == ref.manifest["outcome"]


def test_dropped_and_retained_match_regression_dataset(tmp_path):
    bundle, table = _cohort(tmp_path, exclude_diag=("Subject004",))
    table = _gappy(table)
    s = _settings(blocks=("ec_self",))
    d = regression_dataset(bundle, "ec_self", settings=s, subject_table=table, covariates_table=table)
    features, halves, _ = _derived_twin(bundle, ("ec_self",))
    assert len(features["ec_self"]) == bundle.n_subjects - 1           # the QC exclusion is the caller's rows
    got = _run_features(tmp_path, features, halves, table)
    pb = got.manifest["per_block"]["ec_self"]
    assert pb["dropped"] == d.dropped and pb["retained"] == d.subject_ids
    assert retained_subjects(got.manifest, "ec_self") == d.subject_ids
    assert retained_subjects(got.manifest, "ec_self", list(features["ec_self"].index)) == d.subject_ids


def test_one_grouped_cell_as_a_derived_feature(tmp_path):
    """One cell of a grouped block alone: the fit runs on a 1-column X instead of the block's matrix."""
    bundle, table = _cohort(tmp_path)
    gb = group_bundle(bundle, _groups(tmp_path))
    ref = _run_bundle(tmp_path, gb, table, _settings(blocks=("ec_within",)))
    features, halves, meta = _derived_twin(gb, ("ec_within",))
    cell = "A->A"
    one = {"cell": features["ec_within"][[cell]]}
    got = _run_features(tmp_path, one, {"cell": tuple(h[[cell]] for h in halves["ec_within"])},
                        table, feature_meta={"cell": meta["ec_within"].loc[[cell]]})
    g, r = got.blocks["cell"].features.loc[cell], ref.blocks["ec_within"].features.loc[cell]
    for col in ("b", "se", "t", "df", "partial_r", "p_unc", "p_perm", "reliability_icc_c",
                "disattenuation_ceiling", "roi_source", "roi_target", "n_used"):
        assert g[col] == pytest.approx(r[col], rel=1e-12, abs=1e-12), col
    # within-block corrections differ by design: here the block is the one cell
    assert g["p_fdr"] == g["p_unc"] and g["p_perm_fdr"] == g["p_perm"]


# --- (c) families across derived blocks -----------------------------------------------------------------

def test_families_equal_family_correction_on_the_members(tmp_path):
    bundle, table = _cohort(tmp_path)
    features, halves, _ = _derived_twin(bundle, ("ec_offdiag", "ec_self"))
    seg = features["ec_offdiag"][["R1->R2", "R2->R3"]] - features["ec_offdiag"][["R2->R1", "R3->R2"]].to_numpy()
    seg.columns = ["seg12", "seg23"]
    glob = features["ec_self"].mean(axis=1).to_frame("all")
    fams = {"pair": {"seg": ("seg12",), "glob": None}}
    got = _run_features(tmp_path, {"seg": seg, "glob": glob}, {"seg": None, "glob": None}, table,
                        settings=_settings(families=fams))
    d = regression_dataset(bundle, "ec_self", settings=_settings(blocks=("ec_self",)), subject_table=table,
                           covariates_table=table)
    sched = draw_schedule(len(d.subject_ids), 99, 0)
    # C order, as the runner's row subset leaves X (a pandas F-ordered block takes another BLAS path: last-bit noise)
    a = permutation_regression(np.ascontiguousarray(seg), d.x, d.Z, schedule=sched, subsets={"pair": [0]})
    b = permutation_regression(np.ascontiguousarray(glob), d.x, d.Z, schedule=sched, subsets={"pair": [0]})
    fc = family_correction([FamilyMember("seg", a.t[[0]], a.p_perm[[0]], a.subset_max_null["pair"], a.schedule_hash),
                            FamilyMember("glob", b.t, b.p_perm, b.subset_max_null["pair"], b.schedule_hash)])
    t = got.families.table
    assert list(t["block"]) == ["seg", "glob"] and list(t["feature_id"]) == ["seg12", "all"]
    np.testing.assert_array_equal(t["p_perm_fdr_family"], np.concatenate(fc.p_perm_fdr))
    np.testing.assert_array_equal(t["p_perm_fwer_family"], np.concatenate(fc.p_perm_fwer))
    np.testing.assert_array_equal(got.families.nulls["pair"]["max_abs_t"], fc.max_abs_t_null)
    np.testing.assert_array_equal(t["t"], [a.t[0], b.t[0]])
    assert t["reliability_icc_c"].isna().all()
    assert got.manifest["family_summary"]["pair"]["n_tests"] == 2


# --- (d) the folder round-trips; the manifest -------------------------------------------------------------

def test_round_trip_and_manifest(tmp_path):
    bundle, table = _cohort(tmp_path)
    features, halves, _ = _derived_twin(bundle, ("ec_self",))
    defs = {"ec_self": {"R1->R1": "self-connection of R1"}, "source": "the synthetic bundle"}
    got = _run_features(tmp_path, features, {"ec_self": halves["ec_self"]}, table, definitions=defs,
                        roi_set_label="synthetic")
    assert got.families is None
    m = json.loads((tmp_path / "r" / "d" / "manifest.json").read_text())       # plain JSON
    assert m["analysis"] == "regression_continuous" and m["derived_features"] is True
    assert m["definitions"] == defs and "caller" in m["qc_inclusion"] and m["roi_set_label"] == "synthetic"
    assert all(m[k] is None for k in DERIVED_NULL_KEYS)
    assert m["components"] is None and m["fc_ec_comparison"] is False
    pb = m["per_block"]["ec_self"]
    assert pb["component"] is None and pb["fc_deduplicated"] is False and "split halves" in pb["reliability"]
    assert m["schedule"] == {"seed": 0, "n_permutations": 99, "n_distinct_subject_lists": 1, "supplied": False}
    f = got.blocks["ec_self"].features
    assert (f["roi_source"] == f.index).all() and not f["is_diagonal"].any()   # default feature_meta
    assert f["reliability_icc_c"].notna().all()


def test_supplied_schedule(tmp_path):
    bundle, table = _cohort(tmp_path)
    features, _, _ = _derived_twin(bundle, ("ec_self",))
    n = len(features["ec_self"])
    same = _run_features(tmp_path, features, {"ec_self": None}, table, run_id="s1",
                         schedule=draw_schedule(n, 99, 0))
    drawn = _run_features(tmp_path, features, {"ec_self": None}, table, run_id="s0")
    pd.testing.assert_frame_equal(same.blocks["ec_self"].features, drawn.blocks["ec_self"].features,
                                  check_exact=True)
    assert same.manifest["schedule"]["supplied"] and same.manifest["schedule"]["matches_seed"]
    assert same.manifest["seed"] == 0
    other = _run_features(tmp_path, features, {"ec_self": None}, table, run_id="s2",
                          schedule=draw_schedule(n, 99, 7))
    assert other.manifest["schedule"]["matches_seed"] is False
    assert other.manifest["seed"] is None and other.manifest["schedule"]["seed"] is None
    with pytest.raises(ValueError, match="99"):
        _run_features(tmp_path, features, {"ec_self": None}, table, run_id="s3", schedule=draw_schedule(n, 50, 0))
    two = {"a": features["ec_self"], "b": features["ec_self"].iloc[1:]}
    with pytest.raises(ValueError, match="supplied schedule"):
        _run_features(tmp_path, two, {"a": None, "b": None}, table, run_id="s4", schedule=draw_schedule(n, 99, 0))


# --- (e) the errors ---------------------------------------------------------------------------------------

def test_errors(tmp_path):
    bundle, table = _cohort(tmp_path)
    features, halves, _ = _derived_twin(bundle, ("ec_self",))
    f, (h1, h2) = features["ec_self"], halves["ec_self"]

    def run(feats, hv, **kw):
        return _run_features(tmp_path, feats, hv, table, run_id="e", **kw)

    with pytest.raises(ValueError, match="no halves"):
        run({"x": f}, {})
    with pytest.raises(ValueError, match="not in features"):
        run({"x": f}, {"x": None, "y": None})
    with pytest.raises(ValueError, match="misaligned"):
        run({"x": f}, {"x": (h1.iloc[::-1], h2)})
    with pytest.raises(ValueError, match="misaligned"):
        run({"x": f}, {"x": (h1, h2.iloc[:, ::-1])})
    flat = f.copy()
    flat["R2->R2"] = 1.5
    with pytest.raises(ValueError, match="do not vary"):
        run({"x": flat}, {"x": None})
    with pytest.raises(ValueError, match="repeats 1 subject id"):
        run({"x": pd.concat([f, f.iloc[[0]]])}, {"x": None})
    gap = f.copy()
    gap.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        run({"x": gap}, {"x": None})
    with pytest.raises(ValueError, match="feature columns repeat"):
        run({"x": f.set_axis(["a"] * f.shape[1], axis=1)}, {"x": None})
    with pytest.raises(ValueError, match="definitions"):
        run({"x": f}, {"x": None}, definitions={})
    with pytest.raises(ValueError, match="it names a file"):
        run({"family_x": f}, {"family_x": None})
    with pytest.raises(ValueError, match="leave both unset"):
        run({"x": f}, {"x": None}, settings=_settings(blocks=("ec_self",)))
    with pytest.raises(ValueError, match="fc_ec_comparison"):
        run({"x": f}, {"x": None}, settings=_settings(fc_ec_comparison=True))
    with pytest.raises(ValueError, match="feature_meta"):
        run({"x": f}, {"x": None}, feature_meta={"x": pd.DataFrame({"roi_source": ["a"]}, index=["a"])})
    with pytest.raises(ValueError, match="not in block"):
        run({"x": f}, {"x": None}, settings=_settings(families={"F": {"x": ("nope",)}}))
