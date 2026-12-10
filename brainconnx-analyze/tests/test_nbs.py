"""NBS engine (adapter, D17): graph construction, components, and the test itself."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity.nbs import (
    NO_COMPONENT,
    NbsError,
    component_statistic,
    components,
    edge_index,
    max_component_statistic,
    nbs_test,
    resolve_threshold,
    suprathreshold,
)
from bcx_analyze.core.dataset import AnalysisDataset
from bcx_analyze.core.massuniv import mass_univariate


# --- fixtures ----------------------------------------------------------------

def _rois(n):
    return [f"N{i}" for i in range(n)]


def _offdiag_meta(rois):
    """feature_meta for every off-diagonal directed edge, column-major (source outer)."""
    rows = [(s, t) for s in rois for t in rois if s != t]
    return pd.DataFrame(
        {"roi_source": [s for s, _ in rows], "roi_target": [t for _, t in rows],
         "is_diagonal": [False] * len(rows)},
        index=pd.Index([f"{s}->{t}" for s, t in rows], name="feature_id"),
    )


def _graph_dataset(*, n_nodes, n_subj, effect_edges=(), effect=0.0, seed=0,
                   session_sd=0.3, symmetric=False):
    """Paired two-condition dataset over all directed off-diagonal edges of n_nodes.

    ``effect_edges`` are ``(src, tgt)`` node-index pairs shifted by ``effect`` in
    condition 1. ``symmetric=True`` makes both directions of every pair carry
    identical values (FC-style input).
    """
    rng = np.random.default_rng(seed)
    rois = _rois(n_nodes)
    meta = _offdiag_meta(rois)
    src, tgt = edge_index(meta, rois)
    p = len(meta)
    base = rng.standard_normal((n_subj, p))
    c0 = base + rng.standard_normal((n_subj, p)) * session_sd
    c1 = base + rng.standard_normal((n_subj, p)) * session_sd
    eff = np.zeros(p)
    for s, t in effect_edges:
        eff[(src == s) & (tgt == t)] = effect
    c1 = c1 + eff
    if symmetric:
        # copy the lower-index direction onto the reverse direction
        key = {(int(s), int(t)): j for j, (s, t) in enumerate(zip(src, tgt))}
        for (s, t), j in key.items():
            if s < t:
                k = key[(t, s)]
                c0[:, k] = c0[:, j]
                c1[:, k] = c1[:, j]
    X = np.vstack([c0, c1])
    subs = [f"S{i:03d}" for i in range(n_subj)]
    ds = AnalysisDataset(
        X=X, y=np.array([0] * n_subj + [1] * n_subj),
        groups=np.array(subs + subs, dtype=object),
        feature_meta=meta,
        sample_meta=pd.DataFrame({"subject_id": subs + subs}),
        task="classification",
    )
    return ds, rois


def _clique(nodes):
    return [(s, t) for s in nodes for t in nodes if s != t]


# --- edge_index --------------------------------------------------------------

def test_edge_index_maps_labels_to_node_positions():
    rois = ["A", "B", "C"]
    meta = _offdiag_meta(rois)
    src, tgt = edge_index(meta, rois)
    assert list(meta.index) == ["A->B", "A->C", "B->A", "B->C", "C->A", "C->B"]
    np.testing.assert_array_equal(src, [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(tgt, [1, 2, 0, 2, 0, 1])
    # a different node order changes the indices, not the edges
    src2, tgt2 = edge_index(meta, ["C", "B", "A"])
    np.testing.assert_array_equal(src2, [2, 2, 1, 1, 0, 0])
    np.testing.assert_array_equal(tgt2, [1, 0, 2, 0, 2, 1])


def test_edge_index_rejects_diagonal_and_unknown_rois():
    rois = ["A", "B"]
    meta = _offdiag_meta(rois)
    diag = pd.concat([meta, pd.DataFrame(
        {"roi_source": ["A"], "roi_target": ["A"], "is_diagonal": [True]},
        index=pd.Index(["A->A"], name="feature_id"))])
    with pytest.raises(NbsError, match="self-connection"):
        edge_index(diag, rois)
    with pytest.raises(NbsError, match="not in roi_names"):
        edge_index(meta, ["A"])


# --- suprathreshold ----------------------------------------------------------

def test_suprathreshold_tails_and_nan():
    t = np.array([3.0, -3.0, 1.0, np.nan])
    np.testing.assert_array_equal(suprathreshold(t, 2.0, "both"), [True, True, False, False])
    np.testing.assert_array_equal(suprathreshold(t, 2.0, "pos"), [True, False, False, False])
    np.testing.assert_array_equal(suprathreshold(t, 2.0, "neg"), [False, True, False, False])
    with pytest.raises(NbsError, match="tail"):
        suprathreshold(t, 2.0, "left")


# --- components: the hand-built 6-node directed example ---------------------

def _six_node():
    """Suprathreshold directed edges 0→1(5) 1→0(4) 1→2(3) 3→4(6) 5→4(2.5); threshold 2."""
    rois = _rois(6)
    meta = _offdiag_meta(rois)
    src, tgt = edge_index(meta, rois)
    t = np.zeros(len(meta))
    for (s, g), v in {(0, 1): 5.0, (1, 0): 4.0, (1, 2): 3.0, (3, 4): 6.0, (5, 4): 2.5}.items():
        t[(src == s) & (tgt == g)] = v
    mask = suprathreshold(t, 2.0, "both")
    return meta, src, tgt, t, mask


def _members(labels, meta, cid):
    return set(meta.index[labels == cid])


def test_components_symmetrise_counts_undirected_pairs():
    meta, src, tgt, t, mask = _six_node()
    labels, summ = components(mask, src, tgt, 6, "symmetrise", t=t)
    assert len(summ) == 2
    # {0,1,2}: pairs {0-1, 1-2} → extent 2, 3 directed edges, |t| sum 12
    assert summ.loc[0].to_dict() == {"component_id": 0, "n_edges": 3, "n_nodes": 3,
                                     "extent": 2, "intensity": 12.0}
    # {3,4,5}: pairs {3-4, 5-4} → extent 2, 2 directed edges, |t| sum 8.5
    assert summ.loc[1].to_dict() == {"component_id": 1, "n_edges": 2, "n_nodes": 3,
                                     "extent": 2, "intensity": 8.5}
    assert _members(labels, meta, 0) == {"N0->N1", "N1->N0", "N1->N2"}
    assert _members(labels, meta, 1) == {"N3->N4", "N5->N4"}
    assert (labels == NO_COMPONENT).sum() == len(meta) - 5


def test_components_weak_counts_directed_edges_same_membership():
    meta, src, tgt, t, mask = _six_node()
    labels, summ = components(mask, src, tgt, 6, "weak", t=t)
    assert len(summ) == 2
    assert summ.loc[0].to_dict() == {"component_id": 0, "n_edges": 3, "n_nodes": 3,
                                     "extent": 3, "intensity": 12.0}
    assert summ.loc[1].to_dict() == {"component_id": 1, "n_edges": 2, "n_nodes": 3,
                                     "extent": 2, "intensity": 8.5}
    assert _members(labels, meta, 0) == {"N0->N1", "N1->N0", "N1->N2"}
    assert _members(labels, meta, 1) == {"N3->N4", "N5->N4"}
    # membership identical to symmetrise; extents differ (3 vs 2 for the reciprocal pair)
    sym_labels, sym_summ = components(mask, src, tgt, 6, "symmetrise", t=t)
    np.testing.assert_array_equal(labels, sym_labels)
    assert list(summ["extent"]) == [3, 2] and list(sym_summ["extent"]) == [2, 2]


def test_components_strong_keeps_only_the_reciprocal_cycle():
    meta, src, tgt, t, mask = _six_node()
    labels, summ = components(mask, src, tgt, 6, "strong", t=t)
    assert len(summ) == 1
    assert summ.loc[0].to_dict() == {"component_id": 0, "n_edges": 2, "n_nodes": 2,
                                     "extent": 2, "intensity": 9.0}
    assert _members(labels, meta, 0) == {"N0->N1", "N1->N0"}
    # suprathreshold but inter-SCC edges belong to no component
    for e in ("N1->N2", "N3->N4", "N5->N4"):
        assert mask[meta.index.get_loc(e)] and labels[meta.index.get_loc(e)] == NO_COMPONENT


def test_component_statistic_and_null_max():
    meta, src, tgt, t, mask = _six_node()
    _, summ = components(mask, src, tgt, 6, "weak", t=t)
    np.testing.assert_array_equal(component_statistic(summ, "extent"), [3.0, 2.0])
    np.testing.assert_array_equal(component_statistic(summ, "intensity"), [12.0, 8.5])
    assert max_component_statistic(t, 2.0, "both", src, tgt, 6, "weak", "extent") == 3.0
    assert max_component_statistic(t, 2.0, "both", src, tgt, 6, "symmetrise", "extent") == 2.0
    assert max_component_statistic(t, 2.0, "both", src, tgt, 6, "strong", "intensity") == 9.0
    with pytest.raises(NbsError, match="statistic"):
        component_statistic(summ, "mass")


def test_no_suprathreshold_edges_gives_no_components_and_zero_max():
    meta, src, tgt, t, _ = _six_node()
    mask = suprathreshold(t, 100.0, "both")
    assert not mask.any()
    for rule in ("symmetrise", "weak", "strong"):
        labels, summ = components(mask, src, tgt, 6, rule, t=t)
        assert len(summ) == 0 and (labels == NO_COMPONENT).all()
        assert max_component_statistic(t, 100.0, "both", src, tgt, 6, rule, "extent") == 0.0
    with pytest.raises(NbsError, match="rule"):
        components(mask, src, tgt, 6, "loose", t=t)


# --- resolve_threshold ---------------------------------------------------------

def test_resolve_threshold_exactly_one_and_isf():
    from scipy import stats
    df = np.full(5, 15.0)
    thr, used = resolve_threshold(None, 0.001, df)
    assert used == 15.0 and thr == pytest.approx(stats.t.isf(0.0005, 15))
    assert resolve_threshold(3.0, None, df) == (3.0, 15.0)
    # varying (Welch) df → the smallest finite df drives the single threshold
    thr2, used2 = resolve_threshold(None, 0.01, np.array([10.0, np.nan, 20.0]))
    assert used2 == 10.0 and thr2 == pytest.approx(stats.t.isf(0.005, 10))
    with pytest.raises(NbsError, match="exactly one"):
        resolve_threshold(None, None, df)
    with pytest.raises(NbsError, match="exactly one"):
        resolve_threshold(3.0, 0.01, df)
    with pytest.raises(NbsError, match="threshold_p"):
        resolve_threshold(None, 1.5, df)


# --- nbs_test ------------------------------------------------------------------

N_PERM = 40


def test_planted_connected_cluster_is_one_significant_component():
    cluster = _clique([0, 1, 2, 3])                     # 12 directed edges among 4 nodes
    ds, rois = _graph_dataset(n_nodes=24, n_subj=16, effect_edges=cluster, effect=1.0, seed=1)
    res = nbs_test(ds, rois, n_permutations=N_PERM, seed=0)
    assert res.design == "paired" and res.df == 15.0
    assert res.n_components == 1
    row = res.components.iloc[0]
    assert row["n_edges"] == 12 and row["n_nodes"] == 4
    assert row["extent"] == 6                           # symmetrise: 6 undirected pairs
    assert row["statistic"] == 6 and row["p_fwer"] < 0.1
    assert set(res.feature_ids[i] for i in np.flatnonzero(res.component_id == 0)) == {
        f"N{s}->N{t}" for s, t in cluster}
    assert res.null_max_stat.shape == (N_PERM,)
    assert res.null_max_stat.max() < 6


def test_scattered_effect_edges_form_no_large_component():
    scattered = [(2 * i, 2 * i + 1) for i in range(12)]   # 12 node-disjoint directed edges
    ds, rois = _graph_dataset(n_nodes=24, n_subj=16, effect_edges=scattered, effect=1.0, seed=1)
    res = nbs_test(ds, rois, n_permutations=N_PERM, seed=0)
    assert res.suprathreshold.sum() >= 10
    assert res.components["extent"].max() <= 2
    assert res.components["p_fwer"].min() > 0.05


def test_threshold_p_and_equivalent_threshold_t_identical():
    ds, rois = _graph_dataset(n_nodes=12, n_subj=14, effect_edges=_clique([0, 1, 2]),
                              effect=1.0, seed=2)
    a = nbs_test(ds, rois, threshold_p=0.001, n_permutations=N_PERM, seed=3)
    b = nbs_test(ds, rois, threshold_t=a.threshold_t, threshold_p=None,
                 n_permutations=N_PERM, seed=3)
    assert b.threshold_p is None and b.threshold_t == a.threshold_t
    np.testing.assert_array_equal(a.suprathreshold, b.suprathreshold)
    np.testing.assert_array_equal(a.component_id, b.component_id)
    np.testing.assert_array_equal(a.null_max_stat, b.null_max_stat)
    pd.testing.assert_frame_equal(a.components, b.components)


def test_tail_pos_drops_a_negative_cluster():
    ds, rois = _graph_dataset(n_nodes=12, n_subj=14, effect_edges=_clique([0, 1, 2]),
                              effect=-1.0, seed=4)
    both = nbs_test(ds, rois, tail="both", n_permutations=N_PERM, seed=0)
    neg = nbs_test(ds, rois, tail="neg", n_permutations=N_PERM, seed=0)
    pos = nbs_test(ds, rois, tail="pos", n_permutations=N_PERM, seed=0)
    assert both.n_components == 1 and both.components.iloc[0]["n_edges"] == 6
    assert neg.n_components == 1 and neg.components.iloc[0]["n_edges"] == 6
    assert (pos.suprathreshold & (both.component_id == 0)).sum() == 0
    assert pos.components["n_edges"].sum() < 6
    # sign is recoverable from the persisted per-edge t
    assert (both.t[both.component_id == 0] < 0).all()


def test_symmetric_input_same_components_under_all_rules():
    ds, rois = _graph_dataset(n_nodes=10, n_subj=14, effect_edges=_clique([0, 1, 2, 3]),
                              effect=1.0, seed=5, symmetric=True)
    runs = {r: nbs_test(ds, rois, rule=r, n_permutations=N_PERM, seed=0)
            for r in ("symmetrise", "weak", "strong")}
    ref = runs["weak"]
    for r, res in runs.items():
        np.testing.assert_array_equal(res.component_id, ref.component_id)
        np.testing.assert_array_equal(res.suprathreshold, ref.suprathreshold)
        for c in ("component_id", "n_edges", "n_nodes", "intensity", "p_fwer"):
            np.testing.assert_array_equal(res.components[c], ref.components[c])
    # the only difference is the unit of extent: undirected pairs vs directed edges
    assert (runs["strong"].components["extent"] == ref.components["extent"]).all()
    assert (2 * runs["symmetrise"].components["extent"] == ref.components["extent"]).all()
    assert (ref.components["extent"] == ref.components["n_edges"]).all()


def test_nbs_deterministic_by_seed_and_intensity_statistic():
    ds, rois = _graph_dataset(n_nodes=12, n_subj=14, effect_edges=_clique([0, 1, 2]),
                              effect=1.0, seed=6)
    a = nbs_test(ds, rois, statistic="intensity", n_permutations=N_PERM, seed=11)
    b = nbs_test(ds, rois, statistic="intensity", n_permutations=N_PERM, seed=11)
    c = nbs_test(ds, rois, statistic="intensity", n_permutations=N_PERM, seed=12)
    np.testing.assert_array_equal(a.null_max_stat, b.null_max_stat)
    pd.testing.assert_frame_equal(a.components, b.components)
    assert not np.array_equal(a.null_max_stat, c.null_max_stat)
    assert (a.components["statistic"] == a.components["intensity"]).all()


def test_observed_t_matches_mass_univariate_and_bad_settings_raise():
    ds, rois = _graph_dataset(n_nodes=8, n_subj=10, effect_edges=_clique([0, 1]), effect=1.0)
    res = nbs_test(ds, rois, n_permutations=5, seed=0)
    np.testing.assert_allclose(res.t, mass_univariate(ds)["t"].to_numpy(), rtol=1e-10)
    for kw in ({"tail": "up"}, {"rule": "loose"}, {"statistic": "mass"},
               {"threshold_t": 3.0, "threshold_p": 0.01}):          # both given (R117: one alone is fine)
        with pytest.raises(NbsError):
            nbs_test(ds, rois, n_permutations=5, seed=0, **kw)


def test_identical_conditions_run_clean_with_no_components():
    rng = np.random.default_rng(0)
    rois = _rois(6)
    meta = _offdiag_meta(rois)
    n_subj, p = 8, len(meta)
    base = rng.standard_normal((n_subj, p))
    subs = [f"S{i}" for i in range(n_subj)]
    ds = AnalysisDataset(
        X=np.vstack([base, base]), y=np.array([0] * n_subj + [1] * n_subj),
        groups=np.array(subs + subs, dtype=object), feature_meta=meta,
        sample_meta=pd.DataFrame({"subject_id": subs + subs}), task="classification",
    )
    res = nbs_test(ds, rois, n_permutations=10, seed=0)
    assert res.suprathreshold.sum() == 0 and res.n_components == 0
    assert (res.null_max_stat == 0).all()
    assert (res.component_id == NO_COMPONENT).all()
