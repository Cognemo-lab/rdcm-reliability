"""Tests for D32: connectivity components, the grouped self-connection
block ``ec_self_group``, self-block bar figures, and the motion warning."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    BLOCK_COMPONENT,
    BLOCKS,
    COMPONENTS,
    SELF_BLOCKS,
    WITHIN_BLOCKS,
    ClassificationSettings,
    ComponentError,
    MassUnivSettings,
    MotionWarning,
    NbsError,
    NbsSettings,
    PlscSettings,
    TuningSettings,
    assemble_two_group,
    blocks_for,
    component_of,
    group_bundle,
    load_roi_groups,
    load_roi_set,
    offered_figures,
    plot_coef_bars,
    plot_within_bars,
    render_run,
    resolve_blocks,
    run_classification,
    run_classification_tuning,
    run_mass_univariate,
    run_nbs,
    run_plsc,
)
from bcx_analyze.connectivity.grouping import _matrices_to_vectors, _vectors_to_matrices
from bcx_analyze.core.reliability import per_condition_reliability
from test_grouping import ROIS4, _bundle_from_matrices, _group_file
from test_outcome import _cohort_bundle
from test_outcome import _table as _outcome_table
from test_massuniv_run import LABEL, _write_bundle, conn_labels

ROIS8 = [f"R{k}" for k in range(8)]
LABELS8 = ["G1", "G1", "G1", "G2", "G2", "G2", "G2", "G3"]       # G3 = R7, a singleton
G1_ROIS, G3_ROIS = ("R0", "R1", "R2"), ("R7",)
SELF_IDS = ["G1->G1", "G2->G2", "G3->G3"]                       # every group, singleton included


# --- helpers -----------------------------------------------------------------------

def _self_bundles(tmp_path, *, n_subj=16, effect=1.0, seed=0):
    """Paired 8-ROI bundles with a planted SELF-connection effect, plus their grouped twins.

    Under ``high`` the self-connections of G1's ROIs drop by ``effect`` and the
    singleton G3's rises by ``effect``; G2 and every off-diagonal edge carry only
    session noise. Halves are noisy copies (so reliability is finite and high).
    """
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    conn = conn_labels(ROIS8)
    n_conn = len(conn)
    low = rng.standard_normal((n_subj, n_conn))
    high = low + rng.standard_normal((n_subj, n_conn)) * 0.3
    for r in G1_ROIS:
        high[:, conn.index(f"{r}->{r}")] -= effect
    for r in G3_ROIS:
        high[:, conn.index(f"{r}->{r}")] += effect

    def _mats(base):
        return {
            "ec": base,
            "a1": base + rng.standard_normal((n_subj, n_conn)) * 0.2,
            "a2": base + rng.standard_normal((n_subj, n_conn)) * 0.2,
            "fc": rng.standard_normal((n_subj, n_conn)),
            "fc1": rng.standard_normal((n_subj, n_conn)),
            "fc2": rng.standard_normal((n_subj, n_conn)),
        }

    _write_bundle(tmp_path / "low" / "export", subs, _mats(low), rois=ROIS8)
    _write_bundle(tmp_path / "high" / "export", subs, _mats(high), rois=ROIS8)
    lo, hi = load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)
    g = load_roi_groups(_group_file(tmp_path, "groups.csv", LABELS8), ROIS8)
    return lo, hi, group_bundle(lo, g), group_bundle(hi, g)


def _diag(bundle, key: str) -> np.ndarray:
    """``[S, N]`` ROI self-connections of one matrix of an ungrouped bundle."""
    N = len(bundle.meta["roi_names"])
    A = _vectors_to_matrices(bundle.matrices[key].to_numpy(dtype=float), N)
    return A[:, np.arange(N), np.arange(N)]


def _group_means(d: np.ndarray, labels, groups) -> np.ndarray:
    return np.column_stack([d[:, [k for k, lab in enumerate(labels) if lab == g]].mean(axis=1) for g in groups])


def _pre_d32_grouped(bundle, grouping) -> dict[str, np.ndarray]:
    """The averaging loop of ``group_bundle`` as committed before the grouped self-connections were added,
    copied verbatim — the reference for the byte-for-byte check."""
    M = grouping.membership(bundle.meta["roi_names"])
    N, K = M.shape
    counts = M.T @ (np.ones((N, N)) - np.eye(N)) @ M
    counts = np.where(counts > 0, counts, np.nan)
    out = {}
    for key, df in bundle.matrices.items():
        A = _vectors_to_matrices(df.to_numpy(dtype=float), N)
        idx = np.arange(N)
        A[:, idx, idx] = 0.0
        missing = np.isnan(A)
        sums = np.einsum("ig,sij,jh->sgh", M, np.where(missing, 0.0, A), M)
        n_missing = np.einsum("ig,sij,jh->sgh", M, missing.astype(float), M)
        G = np.where(n_missing > 0, np.nan, sums / counts)
        out[key] = _matrices_to_vectors(G)
    return out


def _motion_table(bundle, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subs = list(bundle.subject_ids)
    return pd.DataFrame({
        "subject_id": subs * 2,
        "condition": ["0"] * len(subs) + ["1"] * len(subs),
        "fd_mean": rng.uniform(0.05, 0.4, size=2 * len(subs)),
    })


FAST_MU = dict(n_permutations=200, seed=0)
FAST_CLF = dict(top_k=3, n_permutations=4, seed=0)
FAST_TUNE = dict(top_k_grid=(2, 5, None), C_grid=(0.1, 1.0), n_splits_inner=3)
FAST_PLSC = dict(n_permutations=50, n_bootstraps=50, seed=0)


# --- 1. the registry ------------------------------------------------------------------

def test_every_block_belongs_to_exactly_one_component():
    # a block added to BLOCKS without a component fails here (and at import of components.py)
    assert set(BLOCK_COMPONENT) == set(BLOCKS)
    assert set(BLOCK_COMPONENT.values()) <= set(COMPONENTS)
    assert set(COMPONENTS) == {"ec_offdiag", "ec_self", "fc"}
    assert {b for b, c in BLOCK_COMPONENT.items() if c == "ec_offdiag"} == {"ec_offdiag", "ec_asym", "ec_sym",
                                                                            "ec_within"}
    assert {b for b, c in BLOCK_COMPONENT.items() if c == "ec_self"} == set(SELF_BLOCKS)
    assert {b for b, c in BLOCK_COMPONENT.items() if c == "fc"} == {"fc", "fc_within"}
    assert WITHIN_BLOCKS == ("ec_within", "fc_within")              # ec_self_group is not a within block
    spec = BLOCKS["ec_self_group"]
    assert (spec.matrix, spec.partition, spec.inclusion, spec.half1, spec.half2) == \
        ("ec_gself", "self", "include_group_diag", "a1_gself", "a2_gself")
    assert spec.grouped is True and spec.singletons is True
    assert not any(BLOCKS[b].singletons for b in BLOCKS if b != "ec_self_group")
    with pytest.raises(ComponentError, match="belongs to no component"):
        component_of("ec_nonsense")


def test_blocks_for_roi_level_and_grouped():
    every = ("ec_offdiag", "ec_self", "fc")
    assert blocks_for(every, grouped=False) == ("ec_offdiag", "ec_self", "fc")
    assert blocks_for(every, grouped=False, pair_blocks=True) == \
        ("ec_offdiag", "ec_asym", "ec_sym", "ec_self", "fc")
    assert blocks_for(every, grouped=True) == ("ec_offdiag", "ec_within", "ec_self_group", "fc", "fc_within")
    assert blocks_for(every, grouped=True, pair_blocks=True) == \
        ("ec_offdiag", "ec_asym", "ec_sym", "ec_within", "ec_self_group", "fc", "fc_within")
    assert blocks_for(every, grouped=True, within=False) == ("ec_offdiag", "ec_self_group", "fc")
    assert blocks_for(("fc", "ec_self"), grouped=False) == ("fc", "ec_self")      # ticked order
    assert blocks_for(("ec_self",), grouped=True) == ("ec_self_group",)


@pytest.mark.parametrize("comps, msg", [
    ((), "components is empty"),
    (("ec_offdiag", "motion"), r"unknown component\(s\) \['motion'\]"),
    (("fc", "fc"), "duplicates"),
])
def test_bad_component_selections_are_hard_errors(comps, msg):
    with pytest.raises(ComponentError, match=msg):
        blocks_for(comps, grouped=False)


def test_resolve_blocks_rules():
    default = ("ec_offdiag", "fc")
    assert resolve_blocks(None, None, grouped=False, default=default) == default
    assert resolve_blocks(("ec_asym",), None, grouped=False, default=default) == ("ec_asym",)
    assert resolve_blocks(None, ("ec_self",), grouped=False, default=default) == ("ec_self",)
    assert resolve_blocks(None, ("ec_self",), grouped=True, default=default) == ("ec_self_group",)
    # blocks + components: blocks used as given when every block is ticked
    assert resolve_blocks(("ec_asym", "fc"), ("ec_offdiag", "fc"), grouped=False, default=default) == \
        ("ec_asym", "fc")
    with pytest.raises(ComponentError, match=r"block 'fc' belongs to component 'fc' \(FC\), which is not ticked"):
        resolve_blocks(("ec_self", "fc"), ("ec_self",), grouped=False, default=default)
    with pytest.raises(ComponentError, match="unknown block 'nope'"):
        resolve_blocks(("nope",), ("ec_self",), grouped=False, default=default)
    with pytest.raises(ComponentError, match="unknown component"):
        resolve_blocks(None, ("self",), grouped=False, default=default)


# --- 2. group_bundle carries the self-connections forward ---------------------------

def test_group_self_mean_equals_member_roi_diagonals_singleton_is_its_roi(tmp_path):
    lo, _, glo, _ = _self_bundles(tmp_path, n_subj=5, seed=1)
    groups = ["G1", "G2", "G3"]
    assert glo.meta["grouping"]["self_matrices"] == ["ec_gself", "a1_gself", "a2_gself"]
    assert "fc_gself" not in glo.matrices and "fc1_gself" not in glo.matrices    # FC diagonal is 1
    for key in ("ec", "a1", "a2"):                                              # halves grouped identically
        G = _vectors_to_matrices(glo.matrices[f"{key}_gself"].to_numpy(dtype=float), 3)
        want = _group_means(_diag(lo, key), LABELS8, groups)
        np.testing.assert_allclose(G[:, np.arange(3), np.arange(3)], want, rtol=0, atol=1e-12)
        off = ~np.eye(3, dtype=bool)
        assert np.isnan(G[:, off]).all()                                          # NaN off the diagonal
    # the singleton G3 is exactly its one ROI (R7)
    g3 = glo.matrices["ec_gself"]["G3->G3"].to_numpy()
    np.testing.assert_array_equal(g3, _diag(lo, "ec")[:, ROIS8.index("R7")])


def test_existing_grouped_matrices_unchanged_byte_for_byte(tmp_path):
    lo, _, glo, _ = _self_bundles(tmp_path, n_subj=4, seed=2)
    g = load_roi_groups(tmp_path / "groups.csv", ROIS8)
    ref = _pre_d32_grouped(lo, g)
    assert set(ref) == {"ec", "fc", "fc1", "fc2", "a1", "a2"}
    for key, vecs in ref.items():
        got = glo.matrices[key].to_numpy(dtype=float)
        assert got.tobytes() == vecs.tobytes(), key                              # incl. NaN bit patterns
    # ec_within on the new bundle reads the same untouched diagonal
    _, _, glo2, ghi2 = _self_bundles(tmp_path / "again", n_subj=4, seed=2)
    ds, _ = assemble_two_group(glo2, ghi2, "ec_within")
    assert list(ds.feature_ids) == ["G1->G1", "G2->G2"]                           # singleton still excluded


def test_self_nan_propagates_to_its_group_only(tmp_path):
    rng = np.random.default_rng(3)
    ec = rng.standard_normal((3, 4, 4))
    ec[0, 1, 1] = np.nan                                                         # subject 0, ROI B self
    b = _bundle_from_matrices(tmp_path, "low", {"ec": ec}, ROIS4)
    gb = group_bundle(b, load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"]), ROIS4))
    gs = gb.matrices["ec_gself"]
    assert np.isnan(gs.loc[gb.subject_ids[0], "X->X"])
    assert np.isfinite(gs.loc[gb.subject_ids[0], "Y->Y"])
    assert np.isfinite(gs[["X->X", "Y->Y"]].iloc[1:].to_numpy()).all()
    # an all-NaN subject row stays all-NaN
    ec2 = rng.standard_normal((2, 4, 4))
    ec2[1] = np.nan
    b2 = _bundle_from_matrices(tmp_path, "low2", {"ec": ec2}, ROIS4)
    gb2 = group_bundle(b2, load_roi_groups(tmp_path / "g.csv", ROIS4))
    assert np.isnan(gb2.matrices["ec_gself"].iloc[1].to_numpy()).all()


def test_meta_diagonal_records_the_self_matrix(tmp_path):
    b = _bundle_from_matrices(tmp_path, "low", {"ec": np.ones((2, 4, 4))}, ROIS4)
    b = replace(b, meta={**b.meta, "diagonal": {"ec": "self-connections", "fc": "1"}})
    gb = group_bundle(b, load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"]), ROIS4))
    assert gb.meta["diagonal"]["ec_gself"].startswith("group mean of member ROIs' self-connections")
    assert gb.meta["grouping"]["self_rule"] == gb.meta["diagonal"]["ec_gself"]


def test_self_matrices_compose_with_the_outcome_split(tmp_path):
    # D31 × D13 × D32: split-then-group equals group-then-split for every matrix, *_gself included
    from bcx_analyze.connectivity import split_by_outcome
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"]), ROIS4)
    bundle = _cohort_bundle(tmp_path / "a", n=12, seed=3)
    s0, s1, _, _ = split_by_outcome(bundle, _outcome_table(n=12, seed=4), "cluster")
    h0, h1, _, _ = split_by_outcome(group_bundle(_cohort_bundle(tmp_path / "b", n=12, seed=3), g),
                                    _outcome_table(n=12, seed=4), "cluster")
    for split_first, group_first in ((group_bundle(s0, g), h0), (group_bundle(s1, g), h1)):
        assert set(split_first.matrices) == set(group_first.matrices) >= {"ec_gself", "a1_gself", "a2_gself"}
        for key in split_first.matrices:
            pd.testing.assert_frame_equal(split_first.matrices[key], group_first.matrices[key])


# --- 3. the ec_self_group block ---------------------------------------------------------

def test_ec_self_group_block_assembly_inclusion_and_reliability(tmp_path):
    lo, hi, glo, ghi = _self_bundles(tmp_path, n_subj=8, seed=4)
    # include_group_diag gates it (like ec_self), include_group_offdiag does not
    glo.qc.loc["Subject000", "include_group_diag"] = False
    glo.qc.loc["Subject001", "include_group_offdiag"] = False
    ds, rep = assemble_two_group(glo, ghi, "ec_self_group")
    assert rep.inclusion == "include_group_diag"
    assert "Subject000" not in set(ds.groups) and "Subject001" in set(ds.groups)
    assert list(ds.feature_ids) == SELF_IDS
    assert ds.feature_meta["is_diagonal"].all()
    assert list(ds.feature_meta["roi_source"]) == ["G1", "G2", "G3"]
    # X / halves are the member-ROI means of the ungrouped bundles' diagonals
    rows = [s for s in lo.subject_ids if s != "Subject000"]
    pos = [lo.subject_ids.index(s) for s in rows]
    want_x = np.vstack([_group_means(_diag(b, "ec"), LABELS8, ["G1", "G2", "G3"])[pos] for b in (lo, hi)])
    want_h1 = np.vstack([_group_means(_diag(b, "a1"), LABELS8, ["G1", "G2", "G3"])[pos] for b in (lo, hi)])
    np.testing.assert_allclose(ds.X, want_x, atol=1e-12)
    np.testing.assert_allclose(ds.aux["half1"], want_h1, atol=1e-12)
    rel = per_condition_reliability(ds, "icc_c")
    assert np.isfinite(rel["reliability_icc_c"]).all() and (rel["reliability_icc_c"] > 0.5).all()


def test_ec_self_still_refused_on_grouped_with_hint_and_self_group_needs_grouping(tmp_path):
    lo, hi, glo, ghi = _self_bundles(tmp_path, n_subj=4, seed=5)
    with pytest.raises(ValueError, match="self-connections were dropped by grouping.*'ec_self_group'"):
        assemble_two_group(glo, ghi, "ec_self")
    with pytest.raises(ValueError, match="requires a grouped bundle"):
        assemble_two_group(lo, hi, "ec_self_group")


# --- 4. runners take components --------------------------------------------------------

def test_mass_univariate_self_component_grouped_and_roi_level(tmp_path):
    lo, hi, glo, ghi = _self_bundles(tmp_path, seed=6)
    g = run_mass_univariate(glo, ghi, LABEL, settings=MassUnivSettings(components=("ec_self",), **FAST_MU),
                            results_root=tmp_path / "r", run_id="mu_gself")
    m = g.manifest
    assert m["blocks"] == ["ec_self_group"] and m["components"] == ["ec_self"]
    assert m["per_block"]["ec_self_group"]["component"] == "ec_self"
    assert m["per_block"]["ec_self_group"]["n_features"] == 3
    assert m["settings_echo"]["components"] == ["ec_self"]
    f = g.blocks["ec_self_group"].features
    assert list(f.index) == SELF_IDS
    assert f.loc["G1->G1", "t"] < 0 and f.loc["G1->G1", "p_fdr"] < 0.05          # planted: G1 drops
    assert f.loc["G3->G3", "t"] > 0 and f.loc["G3->G3", "p_fdr"] < 0.05          # singleton rises
    assert np.isfinite(f["reliability_icc_c"]).all()

    r = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(components=("ec_self",), **FAST_MU),
                            results_root=tmp_path / "r", run_id="mu_self")
    assert r.manifest["blocks"] == ["ec_self"] and r.manifest["per_block"]["ec_self"]["n_features"] == 8


def test_all_components_grouped_batch_each_block_separate(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, seed=7)
    comps = ("ec_offdiag", "ec_self", "fc")
    res = run_mass_univariate(glo, ghi, LABEL, settings=MassUnivSettings(components=comps, n_permutations=50),
                              results_root=tmp_path / "r", run_id="mu_all")
    m = res.manifest
    assert m["blocks"] == ["ec_offdiag", "ec_within", "ec_self_group", "fc", "fc_within"]
    assert {b: m["per_block"][b]["component"] for b in m["blocks"]} == \
        {"ec_offdiag": "ec_offdiag", "ec_within": "ec_offdiag", "ec_self_group": "ec_self",
         "fc": "fc", "fc_within": "fc"}
    assert set(res.blocks) == set(m["blocks"])                                   # one ③ table per block


def test_components_none_keeps_todays_blocks_and_stray_block_refused(tmp_path):
    lo, hi, _, _ = _self_bundles(tmp_path, n_subj=8, seed=8)
    res = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(n_permutations=20),
                              results_root=tmp_path / "r", run_id="mu_default")
    assert res.manifest["blocks"] == ["ec_offdiag", "fc"] and res.manifest["components"] is None
    with pytest.raises(ComponentError, match="block 'fc' belongs to component 'fc'"):
        run_mass_univariate(lo, hi, LABEL,
                            settings=MassUnivSettings(components=("ec_self",), blocks=("ec_self", "fc")),
                            results_root=tmp_path / "r", run_id="x")
    with pytest.raises(ComponentError, match="unknown component"):
        run_classification(lo, hi, LABEL, settings=ClassificationSettings(components=("selfish",)),
                           results_root=tmp_path / "r", run_id="y")


def test_classification_self_component_grouped(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, seed=9)
    res = run_classification(glo, ghi, LABEL, settings=ClassificationSettings(components=("ec_self",), **FAST_CLF),
                             results_root=tmp_path / "r", run_id="clf_gself")
    m = res.manifest
    assert m["blocks"] == ["ec_self_group"] and m["per_block"]["ec_self_group"]["component"] == "ec_self"
    assert m["per_block"]["ec_self_group"]["n_features"] == 3
    assert list(res.blocks["ec_self_group"].features.index) == SELF_IDS
    assert m["pooled_metrics"]["ec_self_group"]["bac"] > 0.65                  # chance = 0.5


def test_tuning_self_component_grid_clipped_to_K(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, n_subj=12, seed=10)
    res = run_classification_tuning(glo, ghi, LABEL,
                                    settings=TuningSettings(components=("ec_self",), **FAST_TUNE),
                                    results_root=tmp_path / "r", run_id="tune_gself")
    m = res.manifest
    assert m["blocks"] == ["ec_self_group"] and m["settings_echo"]["blocks"] == ["ec_self_group"]
    assert m["per_block"]["ec_self_group"]["n_features"] == 3
    assert sorted(res.blocks["ec_self_group"].sweep["top_k"].unique()) == [2, 3]      # (2, 5, None) → (2, 3)


def test_plsc_self_component_grouped(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, seed=11)
    res = run_plsc(glo, ghi, LABEL, settings=PlscSettings(components=("ec_self",), **FAST_PLSC),
                   results_root=tmp_path / "r", run_id="plsc_gself")
    m = res.manifest
    assert m["blocks"] == ["ec_self_group"] and m["settings_echo"]["blocks"] == ["ec_self_group"]
    assert m["components"] == ["ec_self"] and m["per_block"]["ec_self_group"]["component"] == "ec_self"
    sal = res.blocks["ec_self_group"].saliences
    lv1 = sal[sal["lv"] == 1].set_index("feature_id")
    assert list(lv1.index) == SELF_IDS
    # LV1 positive = higher under high: G1 dropped, G3 rose
    assert lv1.loc["G1->G1", "bsr"] < 0 < lv1.loc["G3->G3", "bsr"]
    assert np.isfinite(lv1["reliability_icc_c"]).all()


def test_nbs_refuses_self_component_and_drops_within_blocks(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, n_subj=8, seed=12)
    for comps in (("ec_self",), ("ec_offdiag", "ec_self")):
        with pytest.raises(NbsError, match="component 'ec_self'.*cannot run under NBS"):
            run_nbs(glo, ghi, LABEL, settings=NbsSettings(components=comps, n_permutations=10),
                    results_root=tmp_path / "r", run_id="n")
    res = run_nbs(glo, ghi, LABEL, settings=NbsSettings(components=("ec_offdiag", "fc"), n_permutations=10),
                  results_root=tmp_path / "r", run_id="nbs_comp")
    m = res.manifest
    assert m["blocks"] == ["ec_offdiag", "fc"] and m["components"] == ["ec_offdiag", "fc"]
    assert m["per_block"]["fc"]["component"] == "fc"


# --- 5. motion: a warning, never a gate ---------------------------------------------------

def _run_each(tmp_path, glo, ghi, *, run_tag, **settings_kw):
    """Run all five runners on grouped bundles, two blocks each where the runner allows it."""
    kw = dict(results_root=tmp_path / "r")
    two = ("ec_offdiag", "ec_self")
    yield "mass_univariate_2group", lambda: run_mass_univariate(
        glo, ghi, LABEL, settings=MassUnivSettings(components=two, n_permutations=20, **settings_kw),
        run_id=f"mu_{run_tag}", **kw)
    yield "classification_2group", lambda: run_classification(
        glo, ghi, LABEL, settings=ClassificationSettings(components=two, top_k=2, n_permutations=2,
                                                         **settings_kw),
        run_id=f"clf_{run_tag}", **kw)
    yield "classification_tuning", lambda: run_classification_tuning(
        glo, ghi, LABEL, settings=TuningSettings(components=("ec_self",), top_k_grid=(2,), C_grid=(1.0,),
                                                 n_splits_inner=2, **settings_kw),
        run_id=f"tune_{run_tag}", **kw)
    yield "nbs_2group", lambda: run_nbs(
        glo, ghi, LABEL, settings=NbsSettings(components=("ec_offdiag", "fc"), n_permutations=5, **settings_kw),
        run_id=f"nbs_{run_tag}", **kw)
    yield "plsc", lambda: run_plsc(
        glo, ghi, LABEL, settings=PlscSettings(components=two, n_permutations=5, n_bootstraps=5, **settings_kw),
        run_id=f"plsc_{run_tag}", **kw)


def test_every_runner_warns_once_per_run_when_motion_unset(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, n_subj=8, seed=13)
    for analysis, run in _run_each(tmp_path, glo, ghi, run_tag="nomotion"):
        with pytest.warns(MotionWarning) as rec:
            res = run()
        motion = [w for w in rec if issubclass(w.category, MotionWarning)]
        assert len(motion) == 1, analysis                       # once per run, not once per block
        msg = str(motion[0].message)
        assert analysis in msg and res.run_id in msg and "motion_covariate" in msg
        assert res.manifest["motion_covariate"] is None and res.manifest["motion_adjusted"] is False
        assert res.manifest["settings_echo"]["motion_covariate"] is None


def test_motion_warning_not_swallowed_by_the_once_per_line_registry(tmp_path):
    # Python's "default" action shows a (message, line) once; the run_id in the
    # message keeps a second run from the same line (a loop) visible.
    _, _, glo, ghi = _self_bundles(tmp_path, n_subj=8, seed=14)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("default")
        for k in range(2):
            run_mass_univariate(glo, ghi, LABEL, settings=MassUnivSettings(components=("ec_self",),
                                                                           n_permutations=5),
                                results_root=tmp_path / "r", run_id=f"loop{k}")
    assert sum(issubclass(w.category, MotionWarning) for w in rec) == 2


def test_motion_covariate_set_adjusts_and_does_not_warn(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, n_subj=8, seed=15)
    table = _motion_table(glo)
    kw = dict(results_root=tmp_path / "r", covariates_table=table)
    s = dict(covariates=("fd_mean",), motion_covariate="fd_mean")
    calls = {
        "mu": lambda: run_mass_univariate(glo, ghi, LABEL, settings=MassUnivSettings(
            components=("ec_self",), n_permutations=10, **s), run_id="mu_m", **kw),
        "clf": lambda: run_classification(glo, ghi, LABEL, settings=ClassificationSettings(
            components=("ec_self",), top_k=2, n_permutations=2, **s), run_id="clf_m", **kw),
        "tune": lambda: run_classification_tuning(glo, ghi, LABEL, settings=TuningSettings(
            components=("ec_self",), top_k_grid=(2,), C_grid=(1.0,), n_splits_inner=2, **s),
            run_id="tune_m", **kw),
        "nbs": lambda: run_nbs(glo, ghi, LABEL, settings=NbsSettings(
            components=("ec_offdiag",), n_permutations=5, **s), run_id="nbs_m", **kw),
        "plsc": lambda: run_plsc(glo, ghi, LABEL, settings=PlscSettings(
            components=("ec_self",), n_permutations=5, n_bootstraps=5, **s), run_id="plsc_m", **kw),
    }
    for name, call in calls.items():
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = call()
        assert not [w for w in rec if issubclass(w.category, MotionWarning)], name
        m = res.manifest
        assert m["motion_covariate"] == "fd_mean" and m["motion_adjusted"] is True, name
        assert m["covariates"] == ["fd_mean"], name


def test_motion_covariate_must_also_be_a_covariate(tmp_path):
    _, _, glo, ghi = _self_bundles(tmp_path, n_subj=6, seed=16)
    with pytest.raises(ValueError, match=r"motion_covariate='fd_mean' is not in settings.covariates"):
        run_mass_univariate(glo, ghi, LABEL, settings=MassUnivSettings(motion_covariate="fd_mean"),
                            results_root=tmp_path / "r", run_id="bad")
    with pytest.raises(ValueError, match="must also be a covariate"):
        run_plsc(glo, ghi, LABEL, settings=PlscSettings(components=("ec_self",), motion_covariate="fd_mean",
                                                       covariates=("hr",)),
                 covariates_table=_motion_table(glo).assign(hr=60.0),
                 results_root=tmp_path / "r", run_id="bad2")


# --- 6. figures: self blocks are bars, never matrices ---------------------------------------

def test_self_blocks_render_bars_never_matrices(tmp_path):
    lo, hi, glo, ghi = _self_bundles(tmp_path, seed=17)
    kw = dict(results_root=tmp_path / "r")
    arts = {
        "mu_g": run_mass_univariate(glo, ghi, LABEL, settings=MassUnivSettings(components=("ec_self",),
                                                                               n_permutations=20), run_id="mu_g", **kw),
        "mu_r": run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(components=("ec_self",),
                                                                             n_permutations=20), run_id="mu_r", **kw),
        "clf_g": run_classification(glo, ghi, LABEL, settings=ClassificationSettings(components=("ec_self",),
                                                                                     **FAST_CLF), run_id="clf_g", **kw),
        "clf_r": run_classification(lo, hi, LABEL, settings=ClassificationSettings(components=("ec_self",),
                                                                                   **FAST_CLF), run_id="clf_r", **kw),
        "plsc_g": run_plsc(glo, ghi, LABEL, settings=PlscSettings(components=("ec_self",), **FAST_PLSC),
                           run_id="plsc_g", **kw),
    }
    expected = {
        "mu_g": ["within_bars", "reliability_effect", "null_max_abs_t"],
        "mu_r": ["within_bars", "reliability_effect", "null_max_abs_t"],
        "clf_g": ["cv_folds", "null_bac_auc", "coef_bars"],
        "clf_r": ["cv_folds", "null_bac_auc", "coef_bars"],
        "plsc_g": ["bsr_bars", "design_scores", "null_singular_value"],
    }
    for key, res in arts.items():
        (block,) = res.blocks
        assert [s.name for s in offered_figures(res, block)] == expected[key], key
        paths = render_run(res.path, out_dir=tmp_path / "fig" / key)
        assert len(paths) == 3 and not any("matrix" in p.name for p in paths), key
    # ROI-level ec_self with the group file: ordered by group (8 bars ≤ 40 → labelled rows)
    paths = render_run(arts["mu_r"].path, out_dir=tmp_path / "fig" / "mu_r_g", grouping=tmp_path / "groups.csv")
    assert any(p.name.endswith("__ec_self__within_bars.png") for p in paths)
    # classification on the D13 within blocks: bars too (coef_matrix is between-ROI only)
    res = run_classification(glo, ghi, LABEL, settings=ClassificationSettings(blocks=("ec_offdiag", "ec_within"),
                                                                              **FAST_CLF), run_id="clf_w", **kw)
    assert [s.name for s in offered_figures(res, "ec_within")] == ["cv_folds", "null_bac_auc", "coef_bars"]
    assert [s.name for s in offered_figures(res, "ec_offdiag")] == ["cv_folds", "null_bac_auc", "coef_matrix"]


def _self_table(rois, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(rois)
    t = rng.standard_normal(n) * 2
    return pd.DataFrame({
        "roi_source": rois, "roi_target": rois, "is_diagonal": True,
        "t": t, "cohens_d": t / 4, "p_fdr": np.where(np.abs(t) > 2.5, 0.01, 0.5),
        "p_perm_fwer": np.where(np.abs(t) > 3.5, 0.01, 0.5),
        "mean_coef": t / 10, "selection_frequency": rng.uniform(0, 1, n).round(2),
    }, index=pd.Index([f"{r}->{r}" for r in rois], name="feature_id"))


def test_within_bars_above_40_rois_vertical_with_group_strip(tmp_path):
    rois = [f"roi{k:02d}" for k in range(50)]
    labels = ["A", "B", "C"] * 16 + ["A", "B"]                     # interleaved in file order
    (tmp_path / "g.csv").write_text("\n".join(labels) + "\n")
    grouping = load_roi_groups(tmp_path / "g.csv", rois)
    feats = _self_table(rois)
    fig = plot_within_bars(feats, roi_names=rois, grouping=grouping, order="group", title="ec_self")
    strips = {a.get_label(): a for a in fig.axes}
    assert "group_strip_cols" in strips
    ax = fig.axes[0]
    assert len(ax.patches) == 50 and len(ax.get_xticks()) == 0
    # bar heights follow group order: A's ROIs first
    heights = [p.get_height() for p in ax.patches]
    a_rois = [r for r, lab in zip(rois, labels) if lab == "A"]
    np.testing.assert_allclose(heights[:len(a_rois)], feats.loc[[f"{r}->{r}" for r in a_rois], "cohens_d"])
    # without a grouping: file order, no strip, no labels
    plain = plot_within_bars(feats, roi_names=rois)
    assert "group_strip_cols" not in {a.get_label() for a in plain.axes}
    with pytest.raises(Exception, match="needs a grouping"):
        plot_within_bars(feats, roi_names=rois, order="group")


def test_coef_bars_opacity_is_selection_frequency_and_never_selected_is_grey():
    rois = ["G1", "G2", "G3", "G4"]
    feats = _self_table(rois, seed=3)
    feats["selection_frequency"] = [1.0, 0.4, 0.0, 0.8]
    feats.loc["G4->G4", "mean_coef"] = np.nan                      # ③ writes NaN for a never-selected feature
    fig = plot_coef_bars(feats, roi_names=rois)
    bars = fig.axes[0].patches
    assert len(bars) == 4
    assert bars[0].get_facecolor()[3] == pytest.approx(1.0)
    assert bars[1].get_facecolor()[3] == pytest.approx(0.4)
    import matplotlib.colors as mcolors
    grey = mcolors.to_rgba("#d9d9d9")
    assert bars[2].get_facecolor() == pytest.approx(grey) and bars[2].get_height() == 0.0
    assert bars[3].get_facecolor() == pytest.approx(grey)
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == rois
    with pytest.raises(Exception, match="not a diagonal block"):
        plot_coef_bars(feats.assign(roi_target="G1", is_diagonal=False))
