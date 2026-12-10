"""Tests for the clustering runner, its ③ artifact and the D3 sidecar."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    CovariateError,
    MassUnivSettings,
    OutcomeError,
    clustering_sidecar_path,
    run_clustering,
    run_mass_univariate,
    split_by_outcome,
)
from bcx_analyze.core.clustering import SWEEP_COLUMNS, ClusteringError
from bcx_analyze.core.provenance import code_provenance
from bcx_analyze.core.results import (
    ASSIGNMENT_COLUMNS,
    CLUSTERING_ANALYSIS,
    CLUSTERING_KEY,
    ClusteringResults,
    ResultsError,
    read_results,
    write_results,
)
from test_massuniv_run import LABEL
from test_outcome import _cohort_bundle, _sid

INPUTS = ("symptom_a", "symptom_b", "symptom_c")
N = 24


def _table(n=N, seed=0) -> pd.DataFrame:
    """Subject table: integer ids 101..100+n plus 999 (not in any bundle).

    The first half is a low-score blob (~10), the second half and 999 a high blob
    (~30), so the clusters line up with the cohort bundle's halves (the bundle's
    effect sits on its second half). Subject 105 is missing ``symptom_b``;
    ``age`` is complete; ``note`` is a text column clustering never reads.
    """
    rng = np.random.default_rng(seed)
    ks = [100 + i + 1 for i in range(n)] + [999]
    high = np.array([k - 100 > n // 2 for k in ks])
    centre = np.where(high, 30.0, 10.0)[:, None]
    X = centre + rng.normal(0, 2.0, (len(ks), 3))
    df = pd.DataFrame({"subject_id": ks, **{c: X[:, j].round(1) for j, c in enumerate(INPUTS)}})
    df["age"] = rng.uniform(20, 60, len(ks)).round(0)
    df["note"] = "x"
    df.loc[df.subject_id == 105, "symptom_b"] = np.nan
    return df


def _run(tmp_path, table=None, run_id="cl", **kw):
    kw.setdefault("k", 2)
    kw.setdefault("n_boot", 20)
    return run_clustering(_table() if table is None else table, INPUTS,
                          results_root=tmp_path / "results", run_id=run_id, **kw)


# --- the run ----------------------------------------------------------------------

def test_manifest_and_tables(tmp_path):
    res = _run(tmp_path)
    m = res.manifest
    assert m["analysis"] == CLUSTERING_ANALYSIS and m["schema_version"] == "1"
    assert m["method"] == "kmeans" and m["inputs"] == list(INPUTS) and m["k"] == 2
    assert m["k_range"] == [2, 3, 4] and m["n_boot"] == 20 and m["n_boot_used"] == 20
    assert m["table"] == "<DataFrame>"
    assert m["n_table_rows"] == N + 1 and m["n_retained"] == N
    assert m["dropped"] == {"symptom_b": ["105"]}
    assert m["cluster_sizes"] == {"0": 11, "1": 13}              # low: 101-112 minus 105
    assert m["barred"] == list(INPUTS)
    assert m["written_table"] is None
    means = m["cluster_means"]
    for c in INPUTS:                                             # original units, low < high
        assert 7 < means["0"][c] < 13 and 27 < means["1"][c] < 33
    assert sum(m["centers_z"]["0"].values()) < sum(m["centers_z"]["1"].values())
    assert m["silhouette"] > 0.7 and m["ari_mean"] > 0.99 and m["consensus_mean"] > 0.99
    assert "exploratory" in m["note"]

    t = res.blocks[CLUSTERING_KEY]
    assert list(t.assignments.columns) == list(ASSIGNMENT_COLUMNS)
    ids = t.assignments["subject_id"].tolist()
    assert "105" not in ids and len(ids) == N and ids[0] == "101" and ids[-1] == "999"
    cl = t.assignments.set_index("subject_id")["cluster"]
    assert (cl[[str(k) for k in range(101, 113) if k != 105]] == 0).all()
    assert (cl[[str(k) for k in range(113, 125)] + ["999"]] == 1).all()

    assert list(t.sweep.columns) == list(SWEEP_COLUMNS)
    assert t.sweep["k"].tolist() == [2, 3, 4]
    assert t.sweep["silhouette"].idxmax() == 0                   # k = 2 preferred
    row2 = t.sweep.iloc[0]
    assert row2["silhouette"] == pytest.approx(m["silhouette"])
    assert row2["ari_mean"] == pytest.approx(m["ari_mean"])

    assert t.consensus.shape == (N, N)
    assert t.consensus.index.tolist() == ids and t.consensus.columns.tolist() == ids
    assert t.consensus.loc["101", "113"] == 0.0


def test_chosen_k_outside_range_is_swept(tmp_path):
    res = _run(tmp_path, k=5, k_range=(2, 3), n_boot=5)
    assert res.blocks[CLUSTERING_KEY].sweep["k"].tolist() == [2, 3, 5]
    assert len(res.manifest["cluster_sizes"]) == 5


def test_round_trip_and_files(tmp_path):
    res = _run(tmp_path)
    assert sorted(p.name for p in res.path.iterdir()) == [
        "assignments.parquet", "consensus.parquet", "manifest.json", "sweep.parquet",
    ]
    back = read_results(res.path)
    assert back.manifest == res.manifest == json.loads((res.path / "manifest.json").read_text())
    assert set(back.blocks) == {CLUSTERING_KEY}
    a, b = res.blocks[CLUSTERING_KEY], back.blocks[CLUSTERING_KEY]
    assert isinstance(b, ClusteringResults)
    pd.testing.assert_frame_equal(a.assignments, b.assignments)
    pd.testing.assert_frame_equal(a.sweep, b.sweep)
    pd.testing.assert_frame_equal(a.consensus, b.consensus)
    assert b.consensus.index.name == "subject_id"


def test_deterministic_same_seed(tmp_path):
    t = _table()
    t[list(INPUTS)] = t[list(INPUTS)] + np.random.default_rng(9).normal(0, 8, (len(t), 3))
    r1 = _run(tmp_path, t, run_id="a", seed=3)
    r2 = _run(tmp_path, t, run_id="b", seed=3)
    for name in ("assignments", "sweep", "consensus"):
        pd.testing.assert_frame_equal(getattr(r1.blocks[CLUSTERING_KEY], name),
                                      getattr(r2.blocks[CLUSTERING_KEY], name))
    drop = {"created", "run_id"}
    assert {k: v for k, v in r1.manifest.items() if k not in drop} == \
        {k: v for k, v in r2.manifest.items() if k not in drop}


def test_write_table_and_sidecar(tmp_path):
    src = tmp_path / "subject_table.csv"
    _table().to_csv(src, index=False)
    out = tmp_path / "subject_table_clustered.csv"
    res = _run(tmp_path, table=src, write_table=out)
    assert res.manifest["table"] == "subject_table.csv"
    side = clustering_sidecar_path(out)
    assert side.name == "subject_table_clustered.csv.clustering.json"
    assert res.manifest["written_table"] == {"table": str(out), "sidecar": str(side)}

    written = pd.read_csv(out)
    original = pd.read_csv(src)
    pd.testing.assert_frame_equal(written.drop(columns="cluster"), original)  # the input file + 1 column
    assert written.columns[-1] == "cluster"
    cl = written.set_index("subject_id")["cluster"]
    assert np.isnan(cl[105])                                     # dropped → blank
    assert cl[101] == 0 and cl[999] == 1
    assert set(cl.dropna()) == {0, 1}
    assert "\n105," in out.read_text() and ",x,\n" in out.read_text()   # blank cell, not "nan"

    meta = json.loads(side.read_text())
    assert meta["run_id"] == "cl" and meta["inputs"] == list(INPUTS) and meta["k"] == 2
    assert meta["barred"] == list(INPUTS) and meta["cluster_column"] == "cluster"
    assert meta["cluster_sizes"] == {"0": 11, "1": 13}
    assert meta["source_table"] == "subject_table.csv"
    assert meta["code"] == res.manifest["code"] == code_provenance()  # the code that wrote it


def test_errors(tmp_path):
    t = _table()
    with pytest.raises(ClusteringError, match="at least 2 input columns"):
        run_clustering(t, ["symptom_a"], k=2, results_root=tmp_path, run_id="e")
    with pytest.raises(ClusteringError, match="missing from the subject table"):
        run_clustering(t, ["symptom_a", "nope"], k=2, results_root=tmp_path, run_id="e")
    with pytest.raises(ClusteringError, match="non-numeric"):
        run_clustering(t, ["symptom_a", "note"], k=2, results_root=tmp_path, run_id="e")
    with pytest.raises(ClusteringError, match="'condition' column"):
        _run(tmp_path, t.assign(condition="baseline"))
    with pytest.raises(ClusteringError, match="no 'subject_id' column"):
        _run(tmp_path, t.rename(columns={"subject_id": "id"}))
    with pytest.raises(ClusteringError, match=r"repeat: '101'"):
        _run(tmp_path, pd.concat([t, t.iloc[:1]], ignore_index=True))
    with pytest.raises(ClusteringError, match="already has a 'cluster' column"):
        _run(tmp_path, t.assign(cluster=0))
    with pytest.raises(ClusteringError, match="integers >= 2"):
        _run(tmp_path, k=1)
    with pytest.raises(ClusteringError, match="largest K"):
        _run(tmp_path, t.iloc[:4], k=2)                          # 101-104 → 4 left, K up to 4
    src = tmp_path / "t.csv"
    t.to_csv(src, index=False)
    with pytest.raises(ClusteringError, match="the input table itself"):
        _run(tmp_path, table=src, write_table=src)
    with pytest.raises(ClusteringError, match="folder does not exist"):
        _run(tmp_path, table=src, write_table=tmp_path / "nowhere" / "t.csv")


def test_results_schema_enforced(tmp_path):
    res = _run(tmp_path)
    good = res.blocks[CLUSTERING_KEY]
    man = {"analysis": CLUSTERING_ANALYSIS, "run_id": "x"}
    bad = ClusteringResults(good.assignments.drop(columns="silhouette_sample"), good.sweep, good.consensus)
    with pytest.raises(ResultsError, match="assignments: missing pinned columns"):
        write_results(tmp_path, "x", man, {CLUSTERING_KEY: bad})
    bad = ClusteringResults(good.assignments, good.sweep.drop(columns="ari_sd"), good.consensus)
    with pytest.raises(ResultsError, match="sweep: missing pinned columns"):
        write_results(tmp_path, "x", man, {CLUSTERING_KEY: bad})
    bad = ClusteringResults(good.assignments, good.sweep, good.consensus.iloc[::-1])
    with pytest.raises(ResultsError, match="consensus: index and columns"):
        write_results(tmp_path, "x", man, {CLUSTERING_KEY: bad})
    with pytest.raises(ResultsError, match="exactly one ClusteringResults"):
        write_results(tmp_path, "x", man, {"other": good})
    (res.path / "consensus.parquet").unlink()
    with pytest.raises(ResultsError, match="missing"):
        read_results(res.path)


# --- end to end: clustered table → split → runner, with the D3 sidecar --------------

@pytest.fixture
def clustered(tmp_path):
    src = tmp_path / "subject_table.csv"
    _table().to_csv(src, index=False)
    out = tmp_path / "subject_table_clustered.csv"
    _run(tmp_path, table=src, write_table=out)
    bundle = _cohort_bundle(tmp_path, n=N, effect=2.0, seed=3)
    return bundle, out


def test_written_table_feeds_split_and_mass_univariate(clustered, tmp_path):
    bundle, out = clustered
    b0, b1, labels, rep = split_by_outcome(bundle, out, "cluster", confounds=("age",))
    assert labels == ("cluster=0", "cluster=1")
    assert rep.n_per_class == {"cluster=0": 11, "cluster=1": 12}
    assert rep.missing_outcome == [_sid(105)]                    # dropped by the clustering
    assert rep.table_rows_not_in_bundle == 1                     # 999
    barred = rep.as_meta()["barred"]
    assert barred == {
        "columns": list(INPUTS),
        "sidecar": {"file": "subject_table_clustered.csv.clustering.json", "run_id": "cl",
                    "columns": list(INPUTS)},
    }
    mu = run_mass_univariate(
        b0, b1, LABEL,
        settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=50, covariates=("age",)),
        results_root=tmp_path / "results", run_id="mu_cluster", folder_labels=labels,
        covariates_table=out,
    )
    m = mu.manifest
    assert m["design"] == "unpaired" and m["test"] == "welch_t"
    assert m["source_bundles"]["cluster=0"]["outcome"]["barred"]["columns"] == list(INPUTS)
    assert mu.blocks["ec_offdiag"].features["t"].abs().idxmax() == "A->B"


def test_sidecar_bars_inputs_downstream(clustered, tmp_path):
    bundle, out = clustered
    # an input as a confound of the split → refused, naming the sidecar
    with pytest.raises(OutcomeError, match=r"'symptom_b' are barred.*clustering sidecar "
                                           r"subject_table_clustered\.csv\.clustering\.json"):
        split_by_outcome(bundle, out, "cluster", confounds=("age", "symptom_b"))
    # ... or as the outcome
    with pytest.raises(OutcomeError, match="are barred"):
        split_by_outcome(bundle, out, "symptom_a")
    # barred= still adds to the sidecar
    with pytest.raises(OutcomeError, match=r"'age' are barred.*the barred= argument"):
        split_by_outcome(bundle, out, "cluster", confounds=("age",), barred=("age",))
    _, _, _, rep = split_by_outcome(bundle, out, "cluster", barred=("note",))
    assert rep.as_meta()["barred"]["columns"] == [*INPUTS, "note"]
    assert rep.as_meta()["barred"]["argument"] == ["note"]
    # the runner's covariate loader reads the same sidecar: split without confounds,
    # then try to adjust for an input → refused
    b0, b1, labels, _ = split_by_outcome(bundle, out, "cluster")
    with pytest.raises(CovariateError, match=r"'symptom_c' are barred.*clustering sidecar"):
        run_mass_univariate(
            b0, b1, LABEL,
            settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=10,
                                      covariates=("symptom_c",)),
            results_root=tmp_path / "results", run_id="mu_refused", folder_labels=labels,
            covariates_table=out,
        )
    # a DataFrame has no sidecar: the bar needs barred= there
    df = pd.read_csv(out)
    b0, _, _, rep = split_by_outcome(bundle, df, "cluster", confounds=("symptom_b",))
    assert "barred" not in rep.as_meta()


# --- the clustering sample (restrict_to) -------------------------------------

N_SCANNED = 16                                                   # bundle = 101..116


def _blocks_equal(a, b) -> None:
    for name in ("assignments", "sweep", "consensus"):
        pd.testing.assert_frame_equal(getattr(a.blocks[CLUSTERING_KEY], name),
                                      getattr(b.blocks[CLUSTERING_KEY], name))


def _manifest_core(res) -> dict:
    """The manifest minus what legitimately differs between equivalent runs."""
    return {k: v for k, v in res.manifest.items()
            if k not in {"created", "run_id", "sample", "n_table_rows", "table"}}


@pytest.fixture
def scanned(tmp_path):
    return _cohort_bundle(tmp_path, n=N_SCANNED, effect=2.0, seed=3)


def test_default_sample_is_all(tmp_path):
    m = _run(tmp_path).manifest
    assert m["sample"] == {"mode": "all", "source": None, "n_restrict_ids": None,
                           "n_candidates": N + 1, "restrict_ids_not_in_table": []}


def test_restrict_by_bundle(tmp_path, scanned):
    res = _run(tmp_path, restrict_to=scanned)
    m = res.manifest
    assert m["sample"] == {"mode": "restricted", "source": f"bundle:{LABEL}",
                           "n_restrict_ids": N_SCANNED, "n_candidates": N_SCANNED,
                           "restrict_ids_not_in_table": []}
    assert m["n_table_rows"] == N + 1                            # meanings unchanged
    assert m["n_retained"] == N_SCANNED - 1                      # 105 missing an input
    assert m["dropped"] == {"symptom_b": ["105"]}
    assert m["cluster_sizes"] == {"0": 11, "1": 4}               # 101-112 minus 105 | 113-116
    ids = res.blocks[CLUSTERING_KEY].assignments["subject_id"].tolist()
    assert ids == [str(k) for k in range(101, 117) if k != 105]  # table ids, not bundle ids


def test_restrict_bundle_equals_id_lists(tmp_path, scanned):
    by_bundle = _run(tmp_path, run_id="b", restrict_to=scanned)
    for run_id, ids in [("s", list(scanned.subject_ids)),                 # bundle strings
                        ("i", list(range(101, 101 + N_SCANNED))),         # integers
                        ("t", tuple(str(k) for k in range(101, 117)))]:   # digit strings
        other = _run(tmp_path, run_id=run_id, restrict_to=ids)
        _blocks_equal(by_bundle, other)
        assert _manifest_core(by_bundle) == _manifest_core(other)
        assert other.manifest["sample"]["source"] == "ids"
        assert other.manifest["sample"]["n_candidates"] == N_SCANNED


def test_restrict_equals_prefiltered_table(tmp_path, scanned):
    t = _table()
    t[list(INPUTS)] = t[list(INPUTS)] + np.random.default_rng(9).normal(0, 6, (len(t), 3))
    restricted = _run(tmp_path, t, run_id="r", restrict_to=scanned)
    prefiltered = _run(tmp_path, t[t.subject_id.between(101, 116)], run_id="p")
    _blocks_equal(restricted, prefiltered)                       # z-scored on the sample only
    assert _manifest_core(restricted) == _manifest_core(prefiltered)
    # ... and differs from clustering the whole table (different z-scoring and sample)
    whole = _run(tmp_path, t, run_id="w")
    assert whole.manifest["n_retained"] != restricted.manifest["n_retained"]


def test_restrict_to_every_id_equals_default(tmp_path):
    t = _table()
    default = _run(tmp_path, t, run_id="d")
    every = _run(tmp_path, t, run_id="e", restrict_to=t.subject_id.tolist())
    _blocks_equal(default, every)
    assert _manifest_core(default) == _manifest_core(every)
    assert every.manifest["sample"]["n_candidates"] == N + 1


def test_restrict_ids_not_in_table_echoed(tmp_path):
    ids = [_sid(k) for k in (777, *range(101, 117), 888)]
    m = _run(tmp_path, restrict_to=ids).manifest
    assert m["sample"]["n_restrict_ids"] == N_SCANNED + 2
    assert m["sample"]["n_candidates"] == N_SCANNED
    assert m["sample"]["restrict_ids_not_in_table"] == [_sid(777), _sid(888)]
    # a sample that excludes the incomplete subject drops nobody
    m = _run(tmp_path, run_id="x", restrict_to=[k for k in range(101, 117) if k != 105]).manifest
    assert m["dropped"] == {} and m["n_retained"] == N_SCANNED - 1


def test_restrict_errors(tmp_path):
    with pytest.raises(ClusteringError, match=r"none of its 2 id\(s\) match any of the 25"):
        _run(tmp_path, restrict_to=[_sid(555), _sid(556)])
    with pytest.raises(ClusteringError, match="restrict_to: .*embed no integer: 'Subject_A'"):
        _run(tmp_path, restrict_to=["Subject_A"])                # the shared matcher's error
    with pytest.raises(ClusteringError, match=r"restrict_to ids repeat: '101'"):
        _run(tmp_path, restrict_to=[101, 102, "101"])
    with pytest.raises(ClusteringError, match="iterable of subject ids"):
        _run(tmp_path, restrict_to="sub-00000101")
    with pytest.raises(ClusteringError, match="iterable of subject ids"):
        _run(tmp_path, restrict_to=101)
    with pytest.raises(ClusteringError, match="restrict_to is empty"):
        _run(tmp_path, restrict_to=[])
    with pytest.raises(ClusteringError, match=r"\(of 4 in the sample\).*largest K"):
        _run(tmp_path, restrict_to=[101, 102, 103, 105])


@pytest.fixture
def clustered_restricted(tmp_path, scanned):
    src = tmp_path / "subject_table.csv"
    _table().to_csv(src, index=False)
    out = tmp_path / "subject_table_clustered_imaging.csv"
    _run(tmp_path, table=src, write_table=out, run_id="cl_img", restrict_to=scanned)
    return scanned, src, out


def test_restricted_write_table_and_sidecar(clustered_restricted):
    _, src, out = clustered_restricted
    written = pd.read_csv(out)
    pd.testing.assert_frame_equal(written.drop(columns="cluster"), pd.read_csv(src))
    cl = written.set_index("subject_id")["cluster"]
    outside = [*range(117, 125), 999]
    assert cl[outside].isna().all()                              # outside the sample → blank
    assert np.isnan(cl[105])                                     # dropped → blank
    assert cl.notna().sum() == N_SCANNED - 1
    assert cl[101] == 0 and cl[116] == 1
    meta = json.loads(clustering_sidecar_path(out).read_text())
    assert meta["barred"] == list(INPUTS)                        # D3 bar unchanged
    assert meta["sample"] == {"mode": "restricted", "source": f"bundle:{LABEL}",
                              "n_restrict_ids": N_SCANNED, "n_candidates": N_SCANNED,
                              "restrict_ids_not_in_table": []}


def test_restricted_table_feeds_split(clustered_restricted, tmp_path):
    bundle, _, out = clustered_restricted
    b0, b1, labels, rep = split_by_outcome(bundle, out, "cluster", confounds=("age",))
    assert rep.n_per_class == {"cluster=0": 11, "cluster=1": 4}
    assert rep.missing_outcome == [_sid(105)]
    assert rep.table_rows_not_in_bundle == N + 1 - N_SCANNED
    assert rep.as_meta()["barred"]["sidecar"]["run_id"] == "cl_img"
    with pytest.raises(OutcomeError, match=r"'symptom_b' are barred.*clustering sidecar"):
        split_by_outcome(bundle, out, "cluster", confounds=("symptom_b",))
    mu = run_mass_univariate(
        b0, b1, LABEL,
        settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=20, covariates=("age",)),
        results_root=tmp_path / "results", run_id="mu_img", folder_labels=labels,
        covariates_table=out,
    )
    assert mu.manifest["design"] == "unpaired"


# --- extra_barred: composites of the inputs --------------------------------

def _table_with_total() -> pd.DataFrame:
    """``_table()`` plus ``symptom_total`` — a composite that contains the inputs."""
    t = _table()
    return t.assign(symptom_total=t[list(INPUTS)].mean(axis=1).round(1))


@pytest.fixture
def clustered_total(tmp_path):
    src = tmp_path / "subject_table.csv"
    _table_with_total().to_csv(src, index=False)
    out = tmp_path / "subject_table_clustered.csv"
    res = _run(tmp_path, table=src, write_table=out, extra_barred=("symptom_total",))
    bundle = _cohort_bundle(tmp_path, n=N, effect=2.0, seed=3)
    return bundle, out, res


def test_extra_barred_in_manifest_and_sidecar(clustered_total, tmp_path):
    _, out, res = clustered_total
    union = [*INPUTS, "symptom_total"]
    assert res.manifest["barred"] == union
    meta = json.loads(clustering_sidecar_path(out).read_text())
    assert meta["barred"] == union
    assert meta["inputs"] == list(INPUTS)                        # the inputs stay the inputs
    # an extra that is also an input is deduplicated, order kept
    m = _run(tmp_path, _table_with_total(), run_id="dup",
             extra_barred=["symptom_total", "symptom_b", "symptom_total"]).manifest
    assert m["barred"] == union
    # the fit itself does not depend on what is barred
    plain = _run(tmp_path, _table_with_total(), run_id="plain")
    _blocks_equal(res, plain)
    assert plain.manifest["barred"] == list(INPUTS)


def test_extra_barred_enforced_downstream(clustered_total, tmp_path):
    bundle, out, _ = clustered_total
    with pytest.raises(OutcomeError, match=r"'symptom_total' are barred.*clustering sidecar "
                                           r"subject_table_clustered\.csv\.clustering\.json"):
        split_by_outcome(bundle, out, "cluster", confounds=("age", "symptom_total"))
    with pytest.raises(OutcomeError, match="'symptom_total' are barred"):
        split_by_outcome(bundle, out, "symptom_total")
    b0, b1, labels, rep = split_by_outcome(bundle, out, "cluster", confounds=("age",))
    assert rep.as_meta()["barred"]["sidecar"]["columns"] == [*INPUTS, "symptom_total"]
    with pytest.raises(CovariateError, match=r"'symptom_total' are barred.*clustering sidecar"):
        run_mass_univariate(
            b0, b1, LABEL,
            settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=10,
                                      covariates=("age", "symptom_total")),
            results_root=tmp_path / "results", run_id="mu_refused", folder_labels=labels,
            covariates_table=out,
        )


def test_extra_barred_errors(tmp_path):
    with pytest.raises(ClusteringError, match=r"extra_barred column\(s\) missing.*'symptom_total'"):
        _run(tmp_path, extra_barred=("symptom_total",))           # _table() has no total
    with pytest.raises(ClusteringError, match="got the string 'symptom_total'"):
        _run(tmp_path, _table_with_total(), extra_barred="symptom_total")
