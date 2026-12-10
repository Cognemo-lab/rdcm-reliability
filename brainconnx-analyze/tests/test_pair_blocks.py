"""D15 pair blocks (``ec_asym`` / ``ec_sym``) through assembly and all three runners.

Synthetic fixtures only: the 3-ROI toy writer from ``test_massuniv_run`` and the
paired 8-ROI graph fixture from ``test_nbs_run``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from bcx_analyze.connectivity import (
    ClassificationSettings,
    MassUnivSettings,
    NbsError,
    NbsSettings,
    assemble_two_group,
    load_roi_set,
    pair_transform,
    run_classification,
    run_mass_univariate,
    run_nbs,
    symmetry_r,
    symmetry_summary,
)
from bcx_analyze.core.results import FEATURE_COLUMNS, NBS_EDGE_COLUMNS
from test_massuniv_run import ALL_MATRICES, LABEL, ROIS as ROIS3, _write_bundle, conn_labels
from test_nbs_run import _graph_bundles

META_COLS = ["roi_source", "roi_target", "is_diagonal"]
PAIRS3 = ["R1<>R2", "R1<>R3", "R2<>R3"]
N_PAIRS8 = 8 * 7 // 2


def _random_bundles(tmp_path, n_subj=6, seed=0):
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    n_conn = len(conn_labels(ROIS3))
    for folder in ("low", "high"):
        mats = {key: rng.standard_normal((n_subj, n_conn)) for key in ALL_MATRICES}
        _write_bundle(tmp_path / folder / "export", subs, mats)
    return load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)


# --- assembly on the 3-ROI toy ------------------------------------------------

def test_three_roi_pair_blocks(tmp_path):
    lo, hi = _random_bundles(tmp_path)
    off, _ = assemble_two_group(lo, hi, "ec_offdiag")
    asym, _ = assemble_two_group(lo, hi, "ec_asym")
    sym, _ = assemble_two_group(lo, hi, "ec_sym")

    for ds in (asym, sym):
        assert ds.n_features == 3 and list(ds.feature_meta.index) == PAIRS3
        assert list(ds.feature_meta.columns) == META_COLS
        assert not ds.feature_meta["is_diagonal"].any()
        assert ds.feature_meta["roi_source"].tolist() == ["R1", "R1", "R2"]
        assert ds.feature_meta["roi_target"].tolist() == ["R2", "R3", "R3"]
        assert set(ds.aux) == {"half1", "half2"}
        assert ds.aux["half1"].shape == ds.X.shape
        assert ds.groups.tolist() == off.groups.tolist()

    # pair values are exactly the directed values combined, per the definitions
    ab = off.X[:, [off.feature_ids.index(c) for c in ("R1->R2", "R1->R3", "R2->R3")]]
    ba = off.X[:, [off.feature_ids.index(c) for c in ("R2->R1", "R3->R1", "R3->R2")]]
    np.testing.assert_allclose(asym.X, ab - ba)
    np.testing.assert_allclose(sym.X, (ab + ba) / 2)

    # derived halves are the same transform of a1 / a2
    subs = list(lo.subject_ids)
    expect = np.vstack([
        pair_transform(lo.matrices["a2"], ROIS3, "asym").loc[subs].to_numpy(),
        pair_transform(hi.matrices["a2"], ROIS3, "asym").loc[subs].to_numpy(),
    ])
    np.testing.assert_array_equal(asym.aux["half2"], expect)


# --- symmetry diagnostics ---------------------------------------------------------

def _symmetry_bundles(tmp_path):
    """3 subjects: symmetric EC, antisymmetric EC, all-NaN EC (unavailable subject)."""
    conn = conn_labels(ROIS3)
    idx = {r: i for i, r in enumerate(ROIS3)}
    subs = ["Subject000", "Subject001", "Subject002"]
    ec = np.zeros((3, len(conn)))
    for j, c in enumerate(conn):
        s, t = c.split("->")
        ec[0, j] = 1.0 + idx[s] + idx[t]           # M[s,t] == M[t,s]
        ec[1, j] = float(idx[s] - idx[t])          # M[s,t] == -M[t,s]
    ec[2, :] = np.nan
    mats = {key: ec.copy() for key in ALL_MATRICES}
    for folder in ("low", "high"):
        _write_bundle(tmp_path / folder / "export", subs, mats)
    return load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)


def test_symmetry_r_and_summary(tmp_path):
    lo, hi = _symmetry_bundles(tmp_path)
    r = symmetry_r(lo)
    assert list(r.index) == ["Subject000", "Subject001", "Subject002"]
    assert r["Subject000"] == pytest.approx(1.0)
    assert r["Subject001"] == pytest.approx(-1.0)
    assert np.isnan(r["Subject002"])

    summ = symmetry_summary(lo, hi)                      # default labels: the first / second folder
    assert set(summ) == {"0", "1"}
    for label in ("0", "1"):
        assert set(summ[label]) == {"mean_r", "median_r", "n"}
        assert summ[label]["n"] == 2
        assert summ[label]["mean_r"] == pytest.approx(0.0)
        assert summ[label]["median_r"] == pytest.approx(0.0)
    json.dumps(summ)                                     # JSON-able as promised

    # custom folder labels are honoured
    assert set(symmetry_summary(lo, hi, ("placebo", "drug"))) == {"placebo", "drug"}


# --- runners on the paired 8-ROI graph fixture --------------------------------------

def _assert_symmetry_echo(manifest):
    echo = manifest["ec_symmetry"]
    assert set(echo) == {"0", "1"}
    for label in ("0", "1"):
        assert set(echo[label]) == {"mean_r", "median_r", "n"}
        assert echo[label]["n"] == 16 and np.isfinite(echo[label]["mean_r"])


def test_massuniv_asym_flags_one_direction(tmp_path):
    # effect on R0->R1 only: the pair's asym grows (R0 before R1 ⇒ positive)
    lo, hi = _graph_bundles(tmp_path, effect_edges=["R0->R1"], effect=1.5, seed=11)
    res = run_mass_univariate(
        lo, hi, LABEL, settings=MassUnivSettings(n_permutations=100, seed=0, blocks=("ec_asym", "ec_sym")),
        results_root=tmp_path / "results", run_id="mu_pairs",
    )
    m = res.manifest
    assert m["blocks"] == ["ec_asym", "ec_sym"]
    assert m["per_block"]["ec_asym"]["n_features"] == N_PAIRS8
    assert set(m["exclusion_report"]) == {"ec_asym", "ec_sym"}
    _assert_symmetry_echo(m)
    on_disk = json.loads((tmp_path / "results" / "mu_pairs" / "manifest.json").read_text())
    assert on_disk["ec_symmetry"] == m["ec_symmetry"]

    asym = res.blocks["ec_asym"].features
    assert list(asym.columns) == list(FEATURE_COLUMNS)
    assert len(asym) == N_PAIRS8
    row = asym.loc["R0<>R1"]
    assert row["roi_source"] == "R0" and row["roi_target"] == "R1" and not row["is_diagonal"]
    assert row["mean_diff"] > 1.0 and row["t"] > 0
    assert row["p_fdr"] < 0.05 and row["p_perm_fwer"] < 0.05
    assert np.isfinite(asym["reliability_icc_c"]).all()
    # the one-direction effect is also half-visible in the common mode
    assert res.blocks["ec_sym"].features.loc["R0<>R1", "mean_diff"] == pytest.approx(0.75, abs=0.3)


def test_massuniv_both_directions_null_asym_positive_sym(tmp_path):
    lo, hi = _graph_bundles(tmp_path, effect_edges=["R0->R1", "R1->R0"], effect=1.5, seed=12)
    res = run_mass_univariate(
        lo, hi, LABEL, settings=MassUnivSettings(n_permutations=100, seed=0, blocks=("ec_asym", "ec_sym")),
        results_root=tmp_path / "results", run_id="mu_both",
    )
    asym = res.blocks["ec_asym"].features.loc["R0<>R1"]
    sym = res.blocks["ec_sym"].features.loc["R0<>R1"]
    assert abs(asym["mean_diff"]) < 0.5 and asym["p_fdr"] >= 0.05
    assert sym["mean_diff"] > 1.0 and sym["p_fdr"] < 0.05 and sym["t"] > 0


def test_classification_runs_on_pair_blocks(tmp_path):
    lo, hi = _graph_bundles(tmp_path, effect_edges=["R0->R1"], effect=2.0, seed=13)
    res = run_classification(
        lo, hi, LABEL,
        settings=ClassificationSettings(top_k=10, n_permutations=4, seed=0, blocks=("ec_asym", "ec_sym")),
        results_root=tmp_path / "results", run_id="clf_pairs",
    )
    m = res.manifest
    assert m["analysis"] == "classification_2group" and m["blocks"] == ["ec_asym", "ec_sym"]
    _assert_symmetry_echo(m)
    for block in ("ec_asym", "ec_sym"):
        blk = res.blocks[block]
        assert len(blk.features) == N_PAIRS8
        assert list(blk.features.columns[:3]) == META_COLS
        assert (blk.cv_folds["n_selected"] == 10).all()
        assert len(blk.permnull) == 4
        d = tmp_path / "results" / "clf_pairs"
        for prefix in ("features", "cv_folds", "permnull"):
            assert (d / f"{prefix}_{block}.parquet").is_file()


def test_nbs_on_asym_counts_extent_in_pairs(tmp_path):
    # one direction of each edge of a 3-node clique: three pairs, one component
    edges = ["R0->R1", "R0->R2", "R1->R2"]
    lo, hi = _graph_bundles(tmp_path, effect_edges=edges, effect=1.5, seed=14)
    res = run_nbs(
        lo, hi, LABEL, settings=NbsSettings(n_permutations=30, seed=0, blocks=("ec_asym",)),
        results_root=tmp_path / "results", run_id="nbs_asym",
    )
    m = res.manifest
    assert m["blocks"] == ["ec_asym"] and m["rule"] == "symmetrise"
    _assert_symmetry_echo(m)
    pb = m["per_block"]["ec_asym"]
    assert pb["n_features"] == N_PAIRS8 and pb["n_nodes"] == 8
    assert pb["n_suprathreshold"] == 3 and pb["n_components"] == 1

    blk = res.blocks["ec_asym"]
    assert list(blk.edges.columns) == list(NBS_EDGE_COLUMNS)
    assert len(blk.edges) == N_PAIRS8
    comp = blk.components.iloc[0]
    assert comp["n_edges"] == 3 and comp["extent"] == 3 and comp["n_nodes"] == 3   # pairs, no halving
    assert comp["p_fwer"] < 0.1
    members = set(blk.edges.index[blk.edges["component_id"] == 0])
    assert members == {"R0<>R1", "R0<>R2", "R1<>R2"}
    assert (blk.edges.loc[sorted(members), "t"] > 0).all()


def test_nbs_pair_block_refuses_directed_rules(tmp_path):
    lo, hi = _graph_bundles(tmp_path, seed=15)
    kw = dict(results_root=tmp_path / "results")
    for rule in ("weak", "strong"):
        with pytest.raises(NbsError, match="pair block"):
            run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=5, rule=rule, blocks=("ec_asym",)), **kw)
        with pytest.raises(NbsError, match="pair block"):
            run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=5, rule=rule, blocks=("fc", "ec_sym")), **kw)
    # ec_self stays refused, and the raw blocks still take any rule
    with pytest.raises(NbsError, match="off-diagonal"):
        run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=5, blocks=("ec_self",)), **kw)
    assert not (tmp_path / "results").exists()
    res = run_nbs(lo, hi, LABEL, settings=NbsSettings(n_permutations=5, rule="weak", blocks=("ec_offdiag",)),
                  run_id="weak_ok", **kw)
    assert res.manifest["rule"] == "weak"
