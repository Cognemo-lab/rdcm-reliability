"""Review rows R98–R119 (triage batch 4): the two bugs, the R101 rename, and the new checks.

Synthetic fixtures only. Each test names its row.
"""

from __future__ import annotations

import dataclasses
import json
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    DEFAULT_FOLDER_LABELS,
    AssemblyWarning,
    ClassificationSettings,
    CovariateError,
    GroupingError,
    MassUnivSettings,
    NbsSettings,
    NbsWarning,
    OutcomeError,
    OutcomeWarning,
    TuningSettings,
    assemble_two_group,
    exclusion_field,
    excluded_subjects,
    load_covariates,
    nbs_test,
    run_classification,
    run_classification_tuning,
    run_mass_univariate,
    run_nbs,
    split_by_outcome,
)
from bcx_analyze.connectivity._common import default_run_id, derived_dataset, outcome_stats
from bcx_analyze.connectivity.bundle import subset_bundle
from bcx_analyze.connectivity.nbs import edge_index
from bcx_analyze.core.confounds import ConfoundResidualizer, residualize
from bcx_analyze.core.dataset import AnalysisDataset
from bcx_analyze.core.infold import FoldContext, InFoldError
from bcx_analyze.core.massuniv import MassUnivariateError
from bcx_analyze.core.permutation import permutation_test
from bcx_analyze.core.reliability import ReliabilityWarning, per_condition_reliability
from bcx_analyze.core.results import ResultsError, read_results
from test_massuniv_run import LABEL, _paired_bundles
from test_nbs import _graph_dataset
from test_nbs_run import _graph_bundles
from test_outcome import _cohort_bundle, _table
from test_regress_run import _cohort, _settings
from bcx_analyze.connectivity import run_regression

FAST_MU = dict(n_permutations=19)


def _without(bundle, *keys):
    """A copy of ``bundle`` without the named matrices (e.g. no split halves)."""
    return dataclasses.replace(bundle, matrices={k: v for k, v in bundle.matrices.items() if k not in keys})


def _with_nan_rows(bundle, keys, rows):
    """A copy of ``bundle`` whose ``keys`` matrices are NaN on ``rows`` (positions)."""
    mats = dict(bundle.matrices)
    for k in keys:
        m = mats[k].copy()
        m.iloc[list(rows), :] = np.nan
        mats[k] = m
    return dataclasses.replace(bundle, matrices=mats)


# --- R104: run ids and existing run folders ------------------------------------------------------

def test_r104_run_ids_unique_and_sortable():
    ids = [default_run_id("mu") for _ in range(2000)]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"mu_\d{8}T\d{6}_\d{6}Z", i) for i in ids)
    assert ids == sorted(ids)                                  # fixed width: sorts by time
    assert "." not in ids[0]                                   # it names a folder


def test_r104_two_runs_in_one_second_get_their_own_folders(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, seed=2)
    root = tmp_path / "results"
    a = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), **FAST_MU),
                            results_root=root)
    b = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("fc",), **FAST_MU),
                            results_root=root)
    assert a.run_id != b.run_id and a.path != b.path
    assert list(read_results(a.path).blocks) == ["ec_offdiag"]
    assert list(read_results(b.path).blocks) == ["fc"]          # not both blocks under b's manifest


def test_r104_write_refuses_an_existing_run_folder(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=12, seed=2)
    root = tmp_path / "results"
    first = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), **FAST_MU),
                                results_root=root, run_id="same")
    before = (first.path / "manifest.json").read_text()
    with pytest.raises(ResultsError, match="run folder .* already exists"):
        run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("fc",), **FAST_MU),
                            results_root=root, run_id="same")
    assert (first.path / "manifest.json").read_text() == before     # the first run is untouched
    assert list(read_results(first.path).blocks) == ["ec_offdiag"]


# --- R110: nullable dtypes read as missing --------------------------------------------------------

def test_r110_nullable_outcome_and_confound_are_missing_not_a_crash(tmp_path):
    cohort = _cohort_bundle(tmp_path)
    plain = _table()
    nullable = plain.copy()
    nullable["cluster"] = nullable["cluster"].astype("Int64")      # NaN → pd.NA
    nullable["age"] = nullable["age"].astype("Int64")
    assert nullable["cluster"].isna().sum() == 1 and nullable["age"].isna().sum() == 1
    _, _, _, rep_plain = split_by_outcome(cohort, plain, "cluster", confounds=("age",))
    _, _, _, rep = split_by_outcome(cohort, nullable, "cluster", confounds=("age",))
    assert rep.missing_outcome == rep_plain.missing_outcome and len(rep.missing_outcome) == 1
    assert rep.missing_confound == rep_plain.missing_confound and len(rep.missing_confound["age"]) == 1
    assert rep.n_per_class == rep_plain.n_per_class


# --- R101: the condition names ---------------------------------------------------------------------

def test_r101_new_names_and_no_aliases(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=8, seed=3)
    assert DEFAULT_FOLDER_LABELS == ("0", "1")
    ds, rep = assemble_two_group(bundle_0=lo, bundle_1=hi, block="ec_offdiag")
    assert list(ds.sample_meta["source_folder"].unique()) == ["0", "1"]
    fields = set(dataclasses.asdict(rep))
    assert {"only_in_0", "only_in_1", "unusable_0", "unusable_1"} <= fields
    assert not any(f.endswith(("_low", "_high")) for f in fields)
    with pytest.raises(TypeError):
        assemble_two_group(bundle_low=lo, bundle_high=hi, block="ec_offdiag")     # D36: no alias
    with pytest.raises(TypeError):
        run_mass_univariate(bundle_low=lo, bundle_high=hi, roi_set_label=LABEL, results_root=tmp_path)


def test_r101_manifest_keys_and_an_old_style_manifest_still_reads(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, seed=4)
    res = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), **FAST_MU),
                              results_root=tmp_path / "r", run_id="new")
    ex = res.manifest["exclusion_report"]["ec_offdiag"]
    assert {"only_in_0", "only_in_1", "unusable_0", "unusable_1", "no_split_halves"} <= set(ex)
    assert set(res.manifest["source_bundles"]) == set(res.manifest["ec_symmetry"]) == {"0", "1"}
    # rewrite the manifest as a run before the rename wrote it (old keys and labels)
    path = res.path / "manifest.json"
    m = json.loads(path.read_text())
    m["exclusion_report"]["ec_offdiag"] = {
        k.replace("_0", "_low").replace("_1", "_high"): v
        for k, v in m["exclusion_report"]["ec_offdiag"].items() if k != "no_split_halves"}
    m["source_bundles"] = {"low": m["source_bundles"]["0"], "high": m["source_bundles"]["1"]}
    path.write_text(json.dumps(m))
    old = read_results(res.path)
    old_ex = old.manifest["exclusion_report"]["ec_offdiag"]
    assert "unusable_low" in old_ex and "unusable_0" not in old_ex
    for name in ("only_in", "unusable"):
        for c in (0, 1):
            assert exclusion_field(old_ex, name, c) == ex[f"{name}_{c}"]
    pd.testing.assert_frame_equal(old.blocks["ec_offdiag"].features, res.blocks["ec_offdiag"].features)


def test_r101_old_regression_manifest_still_gives_the_excluded(tmp_path):
    bundle, table = _cohort(tmp_path, exclude_diag=("Subject005",))
    res = run_regression(bundle, LABEL, settings=_settings(blocks=("ec_self",)), subject_table=table,
                         results_root=tmp_path / "r", run_id="g")
    new = excluded_subjects(res.manifest, "ec_self")
    m = json.loads(json.dumps(res.manifest))
    rep = m["exclusion_report"]["ec_self"]
    m["exclusion_report"]["ec_self"] = {"unusable_low": rep["unusable_0"], "unusable_high": rep["unusable_1"]}
    assert excluded_subjects(m, "ec_self") == new and "Subject005" in new


def test_r101_old_covariate_table_labels_need_folder_labels(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, seed=5)
    subs = list(lo.subject_ids)
    table = pd.DataFrame({"subject_id": subs * 2, "condition": ["low"] * len(subs) + ["high"] * len(subs),
                          "hr": np.arange(2 * len(subs), dtype=float)})
    settings = MassUnivSettings(blocks=("ec_offdiag",), covariates=("hr",), **FAST_MU)
    with pytest.raises(CovariateError, match=r"not in folder_labels \('0', '1'\)"):
        run_mass_univariate(lo, hi, LABEL, settings=settings, results_root=tmp_path / "r",
                            covariates_table=table)
    res = run_mass_univariate(lo, hi, LABEL, settings=settings, results_root=tmp_path / "r",
                              covariates_table=table, folder_labels=("low", "high"))
    assert set(res.manifest["source_bundles"]) == {"low", "high"}


# --- R99 / R100: design and halves warnings ---------------------------------------------------------

def test_r99_paired_design_warns_with_counts_only(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, seed=6)
    hi = subset_bundle(hi, list(hi.subject_ids)[:8], record_key="test_subset", record={})  # 2 only in folder 0
    with pytest.warns(AssemblyWarning, match=r"2 subject\(s\) only in folder '0' and 0 only in folder '1'") as rec:
        _, rep = assemble_two_group(lo, hi, "ec_offdiag")
    assert rep.design == "paired" and len(rep.only_in_0) == 2
    assert not any(sid in str(w.message) for w in rec for sid in lo.subject_ids)   # no ids in the warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssemblyWarning)
        assemble_two_group(lo, lo, "ec_offdiag")                                  # fully paired: silent


def test_r100_folder_without_halves_warns_and_is_echoed(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, seed=7)
    hi_bare = _without(hi, "a1", "a2")
    with pytest.warns(AssemblyWarning, match=r"block 'ec_offdiag': folder\(s\) \['1'\] have no split halves"):
        ds, rep = assemble_two_group(lo, hi_bare, "ec_offdiag")
    assert rep.no_split_halves == ["1"] and "half1" not in ds.aux
    with pytest.warns(AssemblyWarning, match="no split halves"):
        res = run_mass_univariate(lo, hi_bare, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), **FAST_MU),
                                  results_root=tmp_path / "r")
    assert res.manifest["exclusion_report"]["ec_offdiag"]["no_split_halves"] == ["1"]
    assert res.blocks["ec_offdiag"].features["reliability_icc_c"].isna().all()
    _, rep_ok = assemble_two_group(lo, hi, "ec_offdiag")
    assert rep_ok.no_split_halves == []


# --- R103: one block-name check -------------------------------------------------------------------

def test_r103_unknown_block_names_the_known_ones(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, seed=8)
    msg = r"unknown block\(s\) \['ec_offdig'\]; known: \['ec_self', 'ec_offdiag'"
    with pytest.raises(ValueError, match=msg):
        assemble_two_group(lo, hi, "ec_offdig")
    kw = dict(results_root=tmp_path / "r")
    with pytest.raises(ValueError, match=msg):
        run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("ec_offdig",), **FAST_MU), **kw)
    with pytest.raises(ValueError, match=msg):
        run_classification(lo, hi, LABEL, settings=ClassificationSettings(blocks=("ec_offdig",),
                                                                          n_permutations=2), **kw)
    with pytest.raises(ValueError, match=msg):
        run_classification_tuning(lo, hi, LABEL, settings=TuningSettings(blocks=("ec_offdig",)), **kw)
    assert not (tmp_path / "r").exists() or not any((tmp_path / "r").iterdir())


# --- R105: is_diagonal read strictly ----------------------------------------------------------------

def test_r105_is_diagonal_text_false_is_false():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.5, 0.1, 0.9]}, index=["s1", "s2", "s3"])
    meta = pd.DataFrame({"roi_source": ["a", "b"], "roi_target": ["a", "b"], "is_diagonal": ["False", "true"]},
                        index=["a", "b"])
    ds = derived_dataset("blk", frame, None, meta, "single")
    assert ds.feature_meta["is_diagonal"].tolist() == [False, True]
    meta.loc["a", "is_diagonal"] = "maybe"
    with pytest.raises(ValueError, match="'is_diagonal' has 1 cell"):
        derived_dataset("blk", frame, None, meta, "single")


def test_r105_nbs_edge_index_reads_is_diagonal_strictly():
    rois = ["R1", "R2", "R3"]
    meta = pd.DataFrame({"roi_source": ["R1", "R2"], "roi_target": ["R2", "R3"],
                         "is_diagonal": ["False", "False"]}, index=["R1->R2", "R2->R3"])
    src, tgt = edge_index(meta, rois)                                         # 'False' was True before
    assert src.tolist() == [0, 1] and tgt.tolist() == [1, 2]
    meta["is_diagonal"] = ["False", ""]
    with pytest.raises(ValueError, match="'is_diagonal' has 1 cell"):
        edge_index(meta, rois)


# --- R106: few distinct outcome values ---------------------------------------------------------------

def test_r106_few_distinct_outcome_values_warn_with_the_count():
    with pytest.warns(OutcomeWarning, match="takes only 3 distinct values"):
        stats = outcome_stats(np.array([0.0, 1, 2, 1, 0, 2]), "severity", "ec_offdiag")
    assert stats["n_distinct"] == 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", OutcomeWarning)
        outcome_stats(np.arange(6, dtype=float), "score", "ec_offdiag")         # 6 values: silent


# --- R107: id and empty-table messages ------------------------------------------------------------------

def test_r107_near_integer_ids_name_the_bad_cells(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=6, seed=9)
    ids = [str(i) for i in range(6)]
    ids[3] = "3a"                                                               # one typo
    table = pd.DataFrame({"subject_id": ids, "age": np.arange(6.0)})
    ds, _ = assemble_two_group(lo, hi, "ec_offdiag")
    with pytest.raises(CovariateError, match=r"not recognised as integer ids.*1 of 6 cell\(s\).*row 4: '3a'"):
        load_covariates(table, ds.sample_meta, ("age",))
    table.loc[3, "subject_id"] = "3"
    assert load_covariates(table, ds.sample_meta, ("age",)).shape == (12, 1)      # fixed: matches


def test_r107_empty_table_is_refused_as_empty(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=6, seed=9)
    ds, _ = assemble_two_group(lo, hi, "ec_offdiag")
    empty = pd.DataFrame({"subject_id": [], "age": []})
    with pytest.raises(CovariateError, match="the subject table is empty"):
        load_covariates(empty, ds.sample_meta, ("age",))
    path = tmp_path / "empty.csv"
    path.write_text("subject_id,age\n")
    with pytest.raises(CovariateError, match="the subject table is empty"):
        load_covariates(path, ds.sample_meta, ("age",))
    with pytest.raises(OutcomeError, match="the subject table is empty"):
        split_by_outcome(_cohort_bundle(tmp_path), path, "age")


# --- R109: rows versus covariates in the residualiser ------------------------------------------------

def test_r109_fit_rows_must_exceed_k_plus_one():
    rng = np.random.default_rng(0)
    X, C = rng.standard_normal((3, 4)), rng.standard_normal((3, 3))
    with pytest.raises(ValueError, match=r"uses 3 row\(s\) for 3 covariate\(s\).*more than 4 rows"):
        residualize(X, C)
    X6, C6 = rng.standard_normal((6, 4)), rng.standard_normal((6, 2))
    with pytest.raises(ValueError, match=r"uses 3 row\(s\) for 2 covariate\(s\)"):
        residualize(X6, C6, fit_on=[0, 1, 2])
    assert residualize(X6, C6, fit_on=[0, 1, 2, 3]).shape == (6, 4)               # 4 > 2 + 1
    ctx = FoldContext(fold_id=0, confounds=C)
    with pytest.raises(InFoldError, match=r"uses 3 row\(s\) for 3 covariate\(s\)"):
        ConfoundResidualizer().fit(X, ctx=ctx)


# --- R111 --------------------------------------------------------------------------------------------

def test_r111_grouping_error_is_a_value_error():
    assert issubclass(GroupingError, ValueError)


# --- R113 / R114: reliability warnings -----------------------------------------------------------------

def _rel_dataset(h1, h2, y):
    n, p = h1.shape
    return AnalysisDataset(
        X=h1.copy(), y=np.asarray(y), groups=np.array([f"s{i}" for i in range(n)], dtype=object),
        aux={"half1": h1, "half2": h2},
        feature_meta=pd.DataFrame(index=pd.Index([f"f{j}" for j in range(p)], name="feature_id")),
        sample_meta=pd.DataFrame({"subject_id": [f"s{i}" for i in range(n)]}), task="classification")


def test_r113_one_condition_without_icc_warns_and_notes():
    rng = np.random.default_rng(1)
    h1 = rng.standard_normal((10, 3))
    h2 = h1 + rng.standard_normal((10, 3)) * 0.3
    y = [0] * 6 + [1] * 4
    h1[7:], h2[7:] = np.nan, np.nan                     # condition 1 keeps one usable subject
    with pytest.warns(ReliabilityWarning, match=r"condition\(s\) \[1\] contribute no reliability"):
        out = per_condition_reliability(_rel_dataset(h1, h2, y))
    assert "the other condition's alone" in out.attrs["reliability_note"]
    alone = per_condition_reliability(_rel_dataset(h1[:6], h2[:6], [0] * 6))
    np.testing.assert_array_equal(out["reliability_icc_c"], alone["reliability_icc_c"])   # value unchanged


def test_r113_manifest_note(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=10, seed=10)
    hi_nan = _with_nan_rows(hi, ("a1", "a2"), range(9))          # folder 1: one usable split half
    with pytest.warns(ReliabilityWarning):
        res = run_mass_univariate(lo, hi_nan, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), **FAST_MU),
                                  results_root=tmp_path / "r")
    assert "contribute no reliability" in res.manifest["per_block"]["ec_offdiag"]["reliability_note"]
    ok = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), **FAST_MU),
                             results_root=tmp_path / "r")
    assert "reliability_note" not in ok.manifest["per_block"]["ec_offdiag"]


def test_r114_partly_non_finite_rows_are_counted():
    rng = np.random.default_rng(2)
    h1 = rng.standard_normal((8, 3))
    h2 = h1 + rng.standard_normal((8, 3)) * 0.3
    y = [0] * 4 + [1] * 4
    h1[0, 1] = np.nan                                   # partly non-finite: warned
    h1[5], h2[5] = np.nan, np.nan                       # a whole NaN row (no split half): expected, not counted
    with pytest.warns(ReliabilityWarning, match=r"^1 subject row\(s\) have split-half values that are only partly"):
        per_condition_reliability(_rel_dataset(h1, h2, y))
    h1[0, 1] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", ReliabilityWarning)
        per_condition_reliability(_rel_dataset(h1, h2, y))


# --- R115: unpaired permutation needs one row per subject -------------------------------------------------

def test_r115_unpaired_permutation_refuses_repeated_subjects():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((6, 2))
    groups = np.array(["a", "a", "b", "c", "d", "e"], dtype=object)    # 'a' in both conditions, others once
    y = np.array([0, 1, 0, 1, 0, 1])
    ds = AnalysisDataset(X=X, y=y, groups=groups, aux={},
                         feature_meta=pd.DataFrame(index=pd.Index(["f0", "f1"], name="feature_id")),
                         sample_meta=pd.DataFrame({"subject_id": groups}), task="classification")
    with pytest.raises(MassUnivariateError, match=r"one row per subject, but 1 subject\(s\) have more than one row"):
        permutation_test(ds, n_permutations=5, seed=0)
    ds_ok = dataclasses.replace(ds, groups=np.array(list("abcdef"), dtype=object))
    assert permutation_test(ds_ok, n_permutations=5, seed=0).design == "unpaired"


# --- R117 / R118: NBS thresholds and the ec_asym tail warning ------------------------------------------

def test_r117_an_explicit_threshold_t_wins():
    ds, rois = _graph_dataset(n_nodes=6, n_subj=10, effect_edges=[(0, 1), (1, 2)], effect=1.5, seed=4)
    a = nbs_test(ds, rois, threshold_t=3.0, n_permutations=20, seed=1)
    b = nbs_test(ds, rois, threshold_t=3.0, threshold_p=None, n_permutations=20, seed=1)   # the old spelling
    assert a.threshold_t == b.threshold_t == 3.0 and a.threshold_p is None
    np.testing.assert_array_equal(a.null_max_stat, b.null_max_stat)
    d = nbs_test(ds, rois, n_permutations=20, seed=1)                                      # neither: p = 0.001
    e = nbs_test(ds, rois, threshold_p=0.001, n_permutations=20, seed=1)
    assert d.threshold_p == 0.001 and d.threshold_t == e.threshold_t


def test_r117_nbs_settings_threshold_t_alone_and_the_default_echo(tmp_path):
    lo, hi = _graph_bundles(tmp_path, n_subj=10)
    kw = dict(results_root=tmp_path / "r")
    t_only = run_nbs(lo, hi, LABEL, settings=NbsSettings(threshold_t=4.0, n_permutations=10, blocks=("ec_offdiag",)), **kw)
    assert t_only.manifest["threshold_t"] == 4.0 and t_only.manifest["threshold_p"] is None
    assert t_only.manifest["settings_echo"]["threshold_p"] is None
    default = run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=10, blocks=("ec_offdiag",)), **kw)
    assert default.manifest["threshold_p"] == default.manifest["settings_echo"]["threshold_p"] == 0.001


def test_r118_one_sided_tail_on_ec_asym_warns_at_run_start(tmp_path):
    lo, hi = _graph_bundles(tmp_path, n_subj=10)
    kw = dict(results_root=tmp_path / "r")
    with pytest.warns(NbsWarning, match="tail='pos'.*roi_names order"):
        run_nbs(lo, hi, LABEL, settings=NbsSettings(tail="pos", blocks=("ec_asym",), n_permutations=5), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NbsWarning)
        run_nbs(lo, hi, LABEL, settings=NbsSettings(tail="both", blocks=("ec_asym",), n_permutations=5), **kw)
        run_nbs(lo, hi, LABEL, settings=NbsSettings(tail="pos", blocks=("ec_offdiag",), n_permutations=5), **kw)
