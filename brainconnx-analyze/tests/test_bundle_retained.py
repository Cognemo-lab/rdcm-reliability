"""Tests for ``connectivity.bundle.subset_bundle`` and ``connectivity.regress_run.retained_subjects``
Synthetic bundles only."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from bcx_analyze.connectivity import (
    BundleError,
    RegressionSettings,
    excluded_subjects,
    regression_dataset,
    retained_subjects,
    run_regression,
    subset_bundle,
)
from bcx_analyze.connectivity.outcome import _subset
from test_regress_run import LABEL, _cohort


def _with_counts(bundle):
    meta = {**copy.deepcopy(bundle.meta), "N_subjects": bundle.n_subjects, "n_subjects": bundle.n_subjects}
    return dataclasses.replace(bundle, meta=meta)


# --- subset_bundle ------------------------------------------------------------------------------------

def test_subset_bundle_order_values_meta_and_counts(tmp_path):
    bundle, _ = _cohort(tmp_path, n=12)
    bundle = _with_counts(bundle)
    ids = bundle.subject_ids
    pick = [ids[9], ids[2], ids[5]]                                  # NOT in bundle order
    record = {"variant": "cut", "excluded": ["x"]}
    sub = subset_bundle(bundle, pick, record_key="motion_exclusion", record=record)
    order = [ids[2], ids[5], ids[9]]
    assert sub.subject_ids == order and sub.n_subjects == 3
    for k, df in bundle.matrices.items():
        assert list(sub.matrices[k].index) == order
        np.testing.assert_array_equal(sub.matrices[k].to_numpy(), df.loc[order].to_numpy())
    assert sub.qc.equals(bundle.qc.loc[order])
    assert sub.conn_labels == bundle.conn_labels and sub.conn_labels is not bundle.conn_labels
    assert sub.label == bundle.label and sub.source_dir == bundle.source_dir
    assert sub.meta["N_subjects"] == sub.meta["n_subjects"] == 3
    assert sub.meta["motion_exclusion"] == record and sub.meta["motion_exclusion"] is not record
    record["excluded"].append("y")                                   # a deep copy: the bundle keeps its record
    assert sub.meta["motion_exclusion"]["excluded"] == ["x"]
    counts = ("N_subjects", "n_subjects")
    assert {k: v for k, v in sub.meta.items() if k not in (*counts, "motion_exclusion")} == {
        k: v for k, v in bundle.meta.items() if k not in counts}
    assert "motion_exclusion" not in bundle.meta
    assert bundle.meta["N_subjects"] == 12                            # the input is untouched


def test_subset_bundle_count_keys_only_where_present(tmp_path):
    bundle, _ = _cohort(tmp_path, n=8)
    sub = subset_bundle(bundle, bundle.subject_ids[:4], record_key="subsample", record={"n": 4})
    assert "N_subjects" not in sub.meta and "n_subjects" not in sub.meta
    assert sub.meta["subsample"] == {"n": 4}


def test_subset_bundle_refuses_unknown_and_repeated_ids(tmp_path):
    bundle, _ = _cohort(tmp_path, n=8)
    ids = bundle.subject_ids
    with pytest.raises(BundleError, match="not subjects"):
        subset_bundle(bundle, [ids[0], "nobody"], record_key="k", record={})
    with pytest.raises(BundleError, match="repeated"):
        subset_bundle(bundle, [ids[0], ids[0]], record_key="k", record={})


def test_outcome_subset_wrapper_keeps_its_meta(tmp_path):
    """outcome._subset's written meta is unchanged: counts updated, the split under ``outcome``."""
    bundle, _ = _cohort(tmp_path, n=10)
    bundle = _with_counts(bundle)
    ids = bundle.subject_ids[1:6]
    rec = {"column": "score", "values": [0, 1]}
    sub = _subset(bundle, ids, rec)
    want = copy.deepcopy(bundle.meta)
    want.update(N_subjects=5, n_subjects=5, outcome=rec)
    assert sub.meta == want and list(sub.meta) == list(want)
    assert sub.subject_ids == ids


# --- retained_subjects -------------------------------------------------------------------------------

def _manifest(block="b", *, unusable=(), not_in=(), miss_y=(), miss_c=None, n_retained, n_subjects=None):
    miss_c = miss_c or {}
    n_dropped = len(set(not_in) | set(miss_y) | {s for v in miss_c.values() for s in v})
    return {"per_block": {block: {"n_subjects": n_retained if n_subjects is None else n_subjects,
                                  "dropped": {"not_in_table": list(not_in), "missing_outcome": list(miss_y),
                                              "missing_covariate": miss_c, "n_dropped": n_dropped,
                                              "n_retained": n_retained}}},
            "exclusion_report": {block: {"unusable_low": sorted(unusable)}}}


def test_retained_subjects_each_drop_reason():
    ids = [f"sub{i:02d}" for i in range(10)]
    m = _manifest(unusable=["sub01"], not_in=["sub03"], miss_y=["sub04"],
                  miss_c={"age": ["sub06", "sub07"], "sex": ["sub07"]}, n_retained=5)
    assert retained_subjects(m, "b", ids) == ["sub00", "sub02", "sub05", "sub08", "sub09"]
    assert retained_subjects(m, "b", ids[::-1]) == ["sub09", "sub08", "sub05", "sub02", "sub00"]   # bundle order
    assert excluded_subjects(m, "b") == {"sub01", "sub03", "sub04", "sub06", "sub07"}
    clean = _manifest(n_retained=10)
    assert retained_subjects(clean, "b", ids) == ids and excluded_subjects(clean, "b") == set()


def test_retained_subjects_mismatch_errors():
    ids = [f"sub{i:02d}" for i in range(6)]
    m = _manifest(miss_y=["sub02"], n_retained=5)
    with pytest.raises(ValueError, match="not in bundle_ids"):
        retained_subjects(m, "b", [s for s in ids if s != "sub02"])
    with pytest.raises(ValueError, match="do not match"):
        retained_subjects(m, "b", ids + ["sub99"])                 # a bundle with a subject the run never saw
    with pytest.raises(ValueError, match="n_subjects 4"):
        retained_subjects(_manifest(miss_y=["sub02"], n_retained=5, n_subjects=4), "b", ids)
    bad = _manifest(miss_y=["sub02"], n_retained=5)
    bad["per_block"]["b"]["dropped"]["n_dropped"] = 2               # the record disagrees with its own lists
    with pytest.raises(ValueError, match="do not match"):
        retained_subjects(bad, "b", ids)
    with pytest.raises(ValueError, match="repeat"):
        retained_subjects(m, "b", ids + ["sub00"])
    with pytest.raises(ValueError, match="no per_block"):
        retained_subjects(m, "other", ids)


def _real_run(tmp_path):
    """run_regression with every drop reason at once — a QC-unusable subject (ec_self only), no table row, a
    missing outcome, a missing covariate; returns (bundle ids, manifest, the rows each block analysed)."""
    ids = [f"Subject{i:03d}" for i in range(30)]                    # _cohort's ids
    bundle, table = _cohort(tmp_path, n=30, exclude_diag=(ids[5],))
    table = table[table.subject_id != ids[0]].copy()
    table.loc[table.subject_id == ids[1], "score"] = np.nan
    table.loc[table.subject_id == ids[2], "age"] = np.nan
    s = RegressionSettings(outcome="score", blocks=("ec_offdiag", "ec_self"), covariates=("age",),
                           n_permutations=19)
    res = run_regression(bundle, LABEL, settings=s, results_root=tmp_path / "r", run_id="rec",
                         subject_table=table, covariates_table=table)
    rows = {b: regression_dataset(bundle, b, settings=s, subject_table=table, covariates_table=table).subject_ids
            for b in s.blocks}
    return bundle.subject_ids, res.manifest, rows


def test_a_new_run_records_the_retained_ids(tmp_path):
    """per_block.<block>.retained is the analysed rows in bundle order = the rebuild, every block."""
    ids, m, rows = _real_run(tmp_path)
    for block, analysed in rows.items():
        pb = m["per_block"][block]
        assert pb["retained"] == analysed
        assert len(pb["retained"]) == pb["n_subjects"] == pb["dropped"]["n_retained"]
        assert retained_subjects(m, block) == analysed                       # no bundle ids needed
        assert retained_subjects(m, block, ids) == analysed                  # checked against the rebuild
    assert set(rows["ec_offdiag"]) - set(rows["ec_self"]) == {ids[5]}       # the QC-unusable, ec_self only
    assert m["exclusion_report"]["ec_self"]["unusable_0"] == [ids[5]]


def test_an_old_manifest_still_rebuilds_and_needs_bundle_ids(tmp_path):
    ids, m, rows = _real_run(tmp_path)
    old = copy.deepcopy(m)
    for pb in old["per_block"].values():
        del pb["retained"]
    for block, analysed in rows.items():
        assert retained_subjects(old, block, ids) == analysed
        with pytest.raises(ValueError, match="has no per_block.*retained"):
            retained_subjects(old, block)
    with pytest.raises(ValueError, match="has no per_block.b.retained"):
        retained_subjects(_manifest(n_retained=3), "b")                     # the synthetic form, too


def test_a_tampered_retained_record_raises(tmp_path):
    ids, m, rows = _real_run(tmp_path)
    block = "ec_offdiag"
    rec = m["per_block"][block]["retained"]

    def tampered(value):
        t = copy.deepcopy(m)
        t["per_block"][block]["retained"] = value
        return t

    swapped = [rec[1], rec[0], *rec[2:]]                                     # same ids, not bundle order
    assert retained_subjects(tampered(swapped), block) == swapped           # consistent on its own …
    with pytest.raises(ValueError, match="is not the list rebuilt"):
        retained_subjects(tampered(swapped), block, ids)                    # … but not the rebuild
    for value, match in (([*rec[:-1], ids[0]], "also recorded as dropped"),   # an excluded id slipped in
                         (rec[:-1], f"holds {len(rec) - 1} ids"),               # one short of n_retained
                         ([*rec[:-1], rec[0]], "repeats 1 id")):
        for args in ((), (ids,)):
            with pytest.raises(ValueError, match=match):
                retained_subjects(tampered(value), block, *args)
    stranger = [*rec[:-1], "Subject999"]                                     # an id the bundle never had
    assert retained_subjects(tampered(stranger), block) == stranger         # only the bundle can tell …
    with pytest.raises(ValueError, match="is not the list rebuilt"):
        retained_subjects(tampered(stranger), block, ids)
