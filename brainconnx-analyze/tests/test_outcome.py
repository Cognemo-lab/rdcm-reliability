"""Tests for the single-cohort table-outcome split (D31)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    ClassificationSettings,
    CovariateError,
    MassUnivSettings,
    NbsSettings,
    OutcomeError,
    TuningSettings,
    group_bundle,
    load_roi_groups,
    load_roi_set,
    run_classification,
    run_classification_tuning,
    run_mass_univariate,
    run_nbs,
    split_by_outcome,
)
from bcx_analyze.connectivity.bundle import MATRIX_KEYS
from test_massuniv_run import LABEL, _write_bundle, conn_labels

ROIS4 = ["A", "B", "C", "D"]
MATRICES = MATRIX_KEYS


# --- fixtures -------------------------------------------------------------------

def _sid(k: int) -> str:
    return f"sub-{k:08d}"                    # prefixed id; first digit run → k


def _cohort_bundle(tmp_path, n=12, *, effect=0.0, seed=0, excluded=()):
    """One-cohort bundle, ids ``sub-00000101 …``; subjects of the second half
    (the table's class 1) get ``effect`` on EC ``A->B``. ``excluded`` ints are
    marked ``include_group_offdiag = False`` in qc (QC stays the runners' job)."""
    rng = np.random.default_rng(seed)
    subs = [_sid(100 + i + 1) for i in range(n)]
    conn = conn_labels(ROIS4)
    ec = rng.standard_normal((n, len(conn)))
    ec[n // 2:, conn.index("A->B")] += effect
    base = {
        "ec": ec,
        "a1": ec + rng.standard_normal(ec.shape) * 0.2,
        "a2": ec + rng.standard_normal(ec.shape) * 0.2,
        "fc": rng.standard_normal(ec.shape),
        "fc1": rng.standard_normal(ec.shape),
        "fc2": rng.standard_normal(ec.shape),
    }
    export = tmp_path / "cohort" / "export"
    _write_bundle(export, subs, base, rois=ROIS4)
    qc = pd.read_csv(export / f"qc_metrics_{LABEL}.csv", dtype={"subject_id": str})
    qc["cc"] = np.linspace(0.1, 0.9, n)
    qc.loc[qc["subject_id"].isin([_sid(k) for k in excluded]), "include_group_offdiag"] = False
    qc.to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)
    return load_roi_set(tmp_path / "cohort", LABEL)


def _table(n=12, seed=1) -> pd.DataFrame:
    """Wide subject table with integer ids 101..100+n, minus the last subject, plus 999.

    - ``cluster``: 0 for the first half, 1 for the second; NaN for 104.
    - ``three``: a 3-valued column; ``score``: continuous.
    - ``age``: confound, NaN for the second subject of class 1.
    - ``ciwa``: NaN for 102 — an unselected column in the covariate tests.
    """
    rng = np.random.default_rng(seed)
    ks = [100 + i + 1 for i in range(n - 1)] + [999]
    half = n // 2
    df = pd.DataFrame({
        "subject_id": ks,
        "cluster": [0.0 if k - 100 <= half else 1.0 for k in ks],
        "three": [float(k % 3) for k in ks],
        "score": rng.normal(50, 10, len(ks)),
        "age": rng.uniform(20, 60, len(ks)).round(0),
        "ciwa": rng.uniform(0, 10, len(ks)).round(1),
    })
    df.loc[df.subject_id == 104, "cluster"] = np.nan
    df.loc[df.subject_id == 100 + half + 2, "age"] = np.nan
    df.loc[df.subject_id == 102, "ciwa"] = np.nan
    return df


@pytest.fixture
def cohort(tmp_path):
    return _cohort_bundle(tmp_path, excluded=(103,))


# --- the split -------------------------------------------------------------------

def test_split_classes_drops_and_meta(cohort):
    table = _table()
    b0, b1, labels, rep = split_by_outcome(cohort, table, "cluster", confounds=("age",))

    assert labels == ("cluster=0", "cluster=1")
    ids0 = [_sid(k) for k in (101, 102, 103, 105, 106)]         # 104: outcome NaN
    ids1 = [_sid(k) for k in (107, 109, 110, 111)]              # 108: age NaN; 112: no row
    assert b0.subject_ids == ids0 and b1.subject_ids == ids1
    assert not set(b0.subject_ids) & set(b1.subject_ids)
    assert rep.n_per_class == {"cluster=0": 5, "cluster=1": 4} and rep.n_retained == 9

    meta = b0.meta["outcome"]
    assert meta == b1.meta["outcome"]
    assert meta == {
        "table": "<DataFrame>",
        "column": "cluster",
        "values": [0, 1],
        "labels": ["cluster=0", "cluster=1"],
        "n_per_class": {"cluster=0": 5, "cluster=1": 4},
        "confounds_required": ["age"],
        "dropped": {
            "not_in_table": [_sid(112)],
            "missing_outcome": [_sid(104)],
            "missing_confound": {"age": [_sid(108)]},
            "table_rows_not_in_bundle": 1,
        },
    }
    json.dumps(meta)                                             # JSON-able for the manifest
    assert "outcome" not in cohort.meta                          # source untouched
    s = rep.summary()
    assert "missing 'age': 1" in s and "not in the bundle (ignored): 1" in s


def test_split_matrices_row_exact_and_qc_sliced(cohort):
    b0, b1, _, _ = split_by_outcome(cohort, _table(), "cluster")
    assert set(b0.matrices) == set(b1.matrices) == set(MATRICES)
    for b in (b0, b1):
        assert b.label == cohort.label and b.source_dir == cohort.source_dir
        assert b.conn_labels == cohort.conn_labels
        for key, df in b.matrices.items():
            pd.testing.assert_frame_equal(df, cohort.matrices[key].loc[b.subject_ids])
        pd.testing.assert_frame_equal(b.qc, cohort.qc.loc[b.subject_ids])
        assert {k: v for k, v in b.meta.items() if k != "outcome"} == cohort.meta
    # QC-excluded 103 is NOT dropped by the split — inclusion is the runners' job
    assert _sid(103) in b0.subject_ids
    assert not bool(b0.qc.loc[_sid(103), "include_group_offdiag"])
    # without confounds, 108 (age NaN) stays
    assert _sid(108) in b1.subject_ids and b1.n_subjects == 5


def test_split_from_csv_and_string_ids(cohort, tmp_path):
    table = _table()
    table["subject_id"] = [_sid(k) for k in table["subject_id"]]  # full string ids
    path = tmp_path / "subject_table.csv"
    table.to_csv(path, index=False)
    b0, b1, _, rep = split_by_outcome(cohort, path, "cluster")
    assert rep.table == "subject_table.csv" and b0.meta["outcome"]["table"] == "subject_table.csv"
    assert rep.n_per_class == {"cluster=0": 5, "cluster=1": 5}
    assert rep.table_rows_not_in_bundle == 1


def test_explicit_labels_and_value_order(cohort):
    _, _, labels, rep = split_by_outcome(
        cohort, _table(), "cluster", labels={1: "high_dis", 0: "low_dis"}
    )
    assert labels == ("low_dis", "high_dis")
    assert rep.n_per_class == {"low_dis": 5, "high_dis": 5}
    # smaller value first even when the values are not 0/1
    t = _table()
    t["cluster"] = t["cluster"].map({0.0: 7.0, 1.0: 2.5})
    b0, _, labels, _ = split_by_outcome(cohort, t, "cluster")
    assert labels == ("cluster=2.5", "cluster=7")
    assert b0.subject_ids[0] == _sid(107)                        # value 2.5 = old class 1
    with pytest.raises(OutcomeError, match="map exactly the outcome values"):
        split_by_outcome(cohort, _table(), "cluster", labels={0: "a", 2: "b"})
    with pytest.raises(OutcomeError, match="distinct non-empty strings"):
        split_by_outcome(cohort, _table(), "cluster", labels={0: "a", 1: "a"})


def test_errors(cohort):
    t = _table()
    with pytest.raises(OutcomeError, match=r"exactly two distinct.*found 3: '0', '1', '2'"):
        split_by_outcome(cohort, t, "three")
    with pytest.raises(OutcomeError, match="exactly two distinct"):
        split_by_outcome(cohort, t, "score")
    # < 2 per class after the drop
    few = t.copy()
    few["cluster"] = [0.0] * (len(few) - 2) + [1.0, 1.0]        # 1 → only 111 and 999
    with pytest.raises(OutcomeError, match="fewer than 2 subjects"):
        split_by_outcome(cohort, few, "cluster")
    # D3 barred gate, outcome and confound side
    with pytest.raises(OutcomeError, match=r"'cluster' are barred"):
        split_by_outcome(cohort, t, "cluster", barred=("cluster", "score"))
    with pytest.raises(OutcomeError, match=r"'score' are barred"):
        split_by_outcome(cohort, t, "cluster", confounds=("age", "score"), barred=("score",))
    # repeated ids — named
    rep = pd.concat([t, t[t.subject_id == 105]], ignore_index=True)
    with pytest.raises(OutcomeError, match=r"one row per subject.*sub-00000105"):
        split_by_outcome(cohort, rep, "cluster")
    long = t.assign(condition="baseline")
    with pytest.raises(OutcomeError, match="'condition' column"):
        split_by_outcome(cohort, long, "cluster")
    with pytest.raises(OutcomeError, match="both the outcome and a confound"):
        split_by_outcome(cohort, t, "cluster", confounds=("cluster",))
    with pytest.raises(OutcomeError, match="missing from the subject table"):
        split_by_outcome(cohort, t, "cluster", confounds=("absent_col",))
    with pytest.raises(OutcomeError, match="non-numeric"):
        split_by_outcome(cohort, t.assign(site="site_a"), "cluster", confounds=("site",))
    b0, _, _, _ = split_by_outcome(cohort, t, "cluster")
    with pytest.raises(OutcomeError, match="already an outcome split"):
        split_by_outcome(b0, t, "cluster")


# --- end to end: the runners on the split bundles --------------------------------

N_E2E = 24


@pytest.fixture
def split_e2e(tmp_path):
    bundle = _cohort_bundle(tmp_path, n=N_E2E, effect=2.0, seed=3)
    table = _table(n=N_E2E, seed=4)
    b0, b1, labels, rep = split_by_outcome(bundle, table, "cluster", confounds=("age",))
    return b0, b1, labels, rep, table


def _assert_outcome_echo(m: dict, labels, rep) -> None:
    assert m["design"] == "unpaired"
    assert set(m["source_bundles"]) == set(labels)
    for lab in labels:
        assert m["source_bundles"][lab]["outcome"] == rep.as_meta()


def test_all_four_runners_on_split(split_e2e, tmp_path):
    b0, b1, labels, rep, _ = split_e2e
    assert rep.n_per_class == {"cluster=0": 11, "cluster=1": 10}
    kw = dict(results_root=tmp_path / "results", folder_labels=labels)
    blocks = ("ec_offdiag", "ec_asym", "ec_sym", "fc")

    mu = run_mass_univariate(
        b0, b1, LABEL, settings=MassUnivSettings(blocks=blocks, n_permutations=100, seed=0),
        run_id="mu_split", **kw,
    )
    _assert_outcome_echo(mu.manifest, labels, rep)
    assert mu.manifest["test"] == "welch_t"
    assert mu.manifest["per_block"]["ec_offdiag"]["n_subjects"] == 21
    assert mu.blocks["ec_offdiag"].features["t"].abs().idxmax() == "A->B"

    clf = run_classification(
        b0, b1, LABEL,
        settings=ClassificationSettings(blocks=blocks, top_k=3, n_splits=3, n_permutations=4, seed=0),
        run_id="clf_split", **kw,
    )
    _assert_outcome_echo(clf.manifest, labels, rep)

    nbs = run_nbs(
        b0, b1, LABEL,
        settings=NbsSettings(blocks=("ec_offdiag", "ec_asym", "fc"), threshold_p=0.05, n_permutations=20),
        run_id="nbs_split", **kw,
    )
    _assert_outcome_echo(nbs.manifest, labels, rep)

    tune = run_classification_tuning(
        b0, b1, LABEL,
        settings=TuningSettings(blocks=("ec_offdiag",), top_k_grid=(3, None), C_grid=(1.0,),
                                n_splits=3, n_splits_inner=2),
        run_id="tune_split", **kw,
    )
    _assert_outcome_echo(tune.manifest, labels, rep)


def test_qc_exclusion_still_applied_by_runner(tmp_path):
    bundle = _cohort_bundle(tmp_path, n=N_E2E, seed=5, excluded=(103,))
    b0, b1, labels, _ = split_by_outcome(bundle, _table(n=N_E2E), "cluster")
    mu = run_mass_univariate(
        b0, b1, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=20),
        results_root=tmp_path / "r", run_id="mu_qc", folder_labels=labels,
    )
    assert _sid(103) in b0.subject_ids
    assert mu.manifest["exclusion_report"]["ec_offdiag"]["unusable_0"] == [_sid(103)]
    assert mu.manifest["per_block"]["ec_offdiag"]["n_subjects"] == len(b0.subject_ids) + len(b1.subject_ids) - 1


def test_covariates_wide_table_with_nan(split_e2e, tmp_path):
    b0, b1, labels, rep, table = split_e2e
    # ciwa (unselected) has a NaN for a retained subject (102); the loader never reads it
    assert _sid(102) in b0.subject_ids and table.loc[table.subject_id == 102, "ciwa"].isna().all()
    kw = dict(results_root=tmp_path / "results", folder_labels=labels, covariates_table=table)
    mu = run_mass_univariate(
        b0, b1, LABEL,
        settings=MassUnivSettings(blocks=("ec_offdiag", "fc"), n_permutations=50, covariates=("age",)),
        run_id="mu_adj", **kw,
    )
    _assert_outcome_echo(mu.manifest, labels, rep)
    assert mu.manifest["covariates"] == ["age"]
    assert mu.manifest["confound_adjustment"] == "ols_residualization_pre_test"
    assert np.isfinite(mu.blocks["ec_offdiag"].features["t"]).all()
    clf = run_classification(
        b0, b1, LABEL,
        settings=ClassificationSettings(blocks=("ec_offdiag",), top_k=3, n_splits=3,
                                        n_permutations=4, covariates=("age",)),
        run_id="clf_adj", **kw,
    )
    assert clf.manifest["confound_adjustment"] == "ols_residualization_in_fold"

    # a confound the split did not require: a retained subject is missing it → refused
    c0, c1, clabels, _ = split_by_outcome(
        _cohort_bundle(tmp_path / "again", n=N_E2E, seed=3), table, "cluster"
    )
    assert _sid(100 + N_E2E // 2 + 2) in c1.subject_ids              # the age-NaN subject
    with pytest.raises(CovariateError, match="non-finite covariate values in column"):
        run_mass_univariate(
            c0, c1, LABEL,
            settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=10, covariates=("age",)),
            results_root=tmp_path / "results", run_id="mu_refused", folder_labels=clabels,
            covariates_table=table,
        )
    # and ciwa, selected, is refused the same way (102 retained, NaN)
    with pytest.raises(CovariateError, match=r"non-finite covariate values in column\(s\) 'ciwa'"):
        run_mass_univariate(
            c0, c1, LABEL,
            settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=10, covariates=("ciwa",)),
            results_root=tmp_path / "results", run_id="mu_refused2", folder_labels=clabels,
            covariates_table=table,
        )


def test_grouping_composes_with_split(split_e2e, tmp_path):
    b0, b1, labels, rep, _ = split_e2e
    gfile = tmp_path / "yeo.csv"
    gfile.write_text("roi_name,group\nA,Vis\nB,Vis\nC,DAN\nD,DAN\nDropped1,DAN\nDropped2,Lim\n")
    g = load_roi_groups(gfile, b0.meta["roi_names"])
    assert g.n_extra_names == 2 and g.group_names == ["Vis", "DAN"]
    g0, g1 = group_bundle(b0, g), group_bundle(b1, g)
    blocks = ("ec_offdiag", "ec_asym", "fc", "ec_within")
    mu = run_mass_univariate(
        g0, g1, LABEL, settings=MassUnivSettings(blocks=blocks, n_permutations=50),
        results_root=tmp_path / "results", run_id="mu_grouped_split", folder_labels=labels,
    )
    m = mu.manifest
    _assert_outcome_echo(m, labels, rep)
    for lab in labels:
        assert m["source_bundles"][lab]["grouping"]["K"] == 2
        assert m["source_bundles"][lab]["grouping"]["n_extra_names"] == 2
    assert m["per_block"]["ec_offdiag"]["n_features"] == 2
    assert m["per_block"]["ec_within"]["n_features"] == 2
    # grouping first, then split, gives the same bundles
    h0, _, _, _ = split_by_outcome(
        group_bundle(_cohort_bundle(tmp_path / "g", n=N_E2E, effect=2.0, seed=3), g),
        _table(n=N_E2E, seed=4), "cluster", confounds=("age",),
    )
    pd.testing.assert_frame_equal(h0.matrices["ec"], g0.matrices["ec"])


# --- D3 sidecar ---------------------------------------------------------------

def test_sidecar_gate_merges_with_argument(cohort, tmp_path):
    path = tmp_path / "t.csv"
    _table().to_csv(path, index=False)
    side = tmp_path / "t.csv.clustering.json"
    # no sidecar yet: behaviour as before, nothing barred recorded
    _, _, _, rep = split_by_outcome(cohort, path, "cluster")
    assert "barred" not in rep.as_meta() and "barred" not in rep.summary()

    side.write_text(json.dumps({"run_id": "cl_x", "barred": ["score", "three"]}))
    with pytest.raises(OutcomeError, match=r"'score' are barred.*sidecar t\.csv\.clustering\.json"):
        split_by_outcome(cohort, path, "cluster", confounds=("score",))
    b0, _, _, rep = split_by_outcome(cohort, path, "cluster", confounds=("age",),
                                     barred=("ciwa", "score"))
    barred = {"columns": ["score", "three", "ciwa"],
              "sidecar": {"file": "t.csv.clustering.json", "run_id": "cl_x",
                          "columns": ["score", "three"]},
              "argument": ["ciwa", "score"]}
    assert rep.as_meta()["barred"] == barred == b0.meta["outcome"]["barred"]
    assert "barred (D3): ['score', 'three', 'ciwa'] from sidecar t.csv.clustering.json + argument" \
        in rep.summary()
    # the same file as a DataFrame has no sidecar
    _, _, _, rep = split_by_outcome(cohort, pd.read_csv(path), "cluster", confounds=("score",))
    assert "barred" not in rep.as_meta()

    # a sidecar that cannot say what it bars is refused, not ignored
    side.write_text(json.dumps({"run_id": "cl_x"}))
    with pytest.raises(OutcomeError, match="no list of column names under 'barred'"):
        split_by_outcome(cohort, path, "cluster")
    side.write_text("{not json")
    with pytest.raises(OutcomeError, match="not valid JSON"):
        split_by_outcome(cohort, path, "cluster")
