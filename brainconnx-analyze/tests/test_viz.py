"""The visualization stage over interface ③ (core.viz + connectivity.viz).

Artifacts come from the existing runner fixtures (tiny permutation counts), built
once per module. Every test is headless: figures are ``matplotlib.figure.Figure``
objects, never ``pyplot``; nothing needs a display.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from bcx_analyze.connectivity import (
    ClassificationSettings,
    MassUnivSettings,
    NbsSettings,
    TuningSettings,
    load_roi_groups,
    run_classification,
    run_classification_tuning,
    run_mass_univariate,
    run_nbs,
)
from bcx_analyze.connectivity.viz import (
    ANTISYMMETRIC_PAIR_BLOCKS,
    FIGURES,
    SYMMETRIC_PAIR_BLOCKS,
    block_kind,
    direction_pair_rows,
    group_order,
    is_grouped,
    matrix_from_features,
    offered_figures,
    pair_mirror,
    plot_direction_pairs,
    plot_matrix,
    plot_nbs_component,
    plot_within_bars,
    render_run,
    roi_names_of,
    significance_mask,
    truncate_label,
)
from bcx_analyze.core.results import read_results
from bcx_analyze.core.viz import (
    PairedRow,
    VizError,
    plot_cv_folds,
    plot_cv_r2,
    plot_null_histogram,
    plot_null_histograms,
    plot_paired_contrasts,
    plot_predicted_observed,
    plot_reliability_effect,
    plot_tuning_curve,
    significance_tier,
)
from test_grouping import _grouped_graph_bundles
from test_massuniv_run import LABEL, _paired_bundles
from test_nbs_run import _graph_bundles

MASKED_GREY = np.array([0xD9, 0xD9, 0xD9]) / 255.0


# --- artifacts (built once) ------------------------------------------------------

@pytest.fixture(scope="module")
def artifacts(tmp_path_factory) -> dict[str, Path]:
    """The four artifact types on synthetic bundles: mu (with pair + within blocks), clf, nbs, tune."""
    root = tmp_path_factory.mktemp("viz")
    out = {}

    lo, hi = _paired_bundles(root / "mu", n_subj=16, effect_conn="R3->R1", effect=2.0, seed=1)
    res = run_mass_univariate(
        lo, hi, LABEL,
        settings=MassUnivSettings(n_permutations=20, seed=0,
                                  blocks=("ec_offdiag", "ec_asym", "ec_sym", "fc")),
        results_root=root / "results", run_id="mu_viz",
    )
    out["mu"] = res.path

    glo, ghi = _grouped_graph_bundles(root / "mug", n_subj=16, effect=1.5, seed=2)
    res = run_mass_univariate(
        glo, ghi, LABEL,
        settings=MassUnivSettings(n_permutations=20, seed=0, blocks=("ec_offdiag", "ec_within")),
        results_root=root / "results", run_id="mu_grouped_viz",
    )
    out["mu_grouped"] = res.path

    lo, hi = _paired_bundles(root / "clf", n_subj=12, effect_conn="R1->R2", effect=2.0, seed=3)
    res = run_classification(
        lo, hi, LABEL, settings=ClassificationSettings(top_k=4, n_permutations=6, seed=0),
        results_root=root / "results", run_id="clf_viz",
    )
    out["clf"] = res.path

    lo, hi = _graph_bundles(root / "nbs", n_subj=16, seed=1)
    res = run_nbs(
        lo, hi, LABEL, settings=NbsSettings(n_permutations=20, seed=0),
        results_root=root / "results", run_id="nbs_viz",
    )
    out["nbs"] = res.path

    lo, hi = _graph_bundles(root / "tune", n_subj=12, seed=1)
    res = run_classification_tuning(
        lo, hi, LABEL,
        settings=TuningSettings(top_k_grid=(5, 10, None), C_grid=(0.1, 1.0), n_splits_inner=3),
        results_root=root / "results", run_id="tune_viz",
    )
    out["tune"] = res.path
    return out


def _mu_features(n=6, seed=0, rois=("R1", "R2", "R3")) -> pd.DataFrame:
    """A hand-built directed mass-univariate feature table (all off-diagonal cells)."""
    rng = np.random.default_rng(seed)
    ids = [f"{s}->{t}" for s in rois for t in rois if s != t]
    df = pd.DataFrame({
        "roi_source": [i.split("->")[0] for i in ids],
        "roi_target": [i.split("->")[1] for i in ids],
        "is_diagonal": False,
        "t": rng.standard_normal(len(ids)),
        "cohens_d": rng.standard_normal(len(ids)),
        "p_fdr": rng.uniform(size=len(ids)),
        "p_perm_fwer": rng.uniform(size=len(ids)),
        "reliability_icc_c": rng.uniform(size=len(ids)),
    }, index=pd.Index(ids, name="feature_id"))
    return df


# --- 5. matrix_from_features orientation -------------------------------------------

def test_directed_feature_lands_at_target_row_source_column():
    rois = ["R1", "R2", "R3"]
    df = pd.DataFrame({"roi_source": ["R3"], "roi_target": ["R1"], "is_diagonal": [False], "t": [7.0]},
                      index=pd.Index(["R3->R1"], name="feature_id"))
    M = matrix_from_features(df, rois, "t")
    assert M.shape == (3, 3)
    assert M[0, 2] == 7.0                      # [row R1 (target), col R3 (source)]
    assert np.isnan(M).sum() == 8


def test_pair_ids_fill_upper_triangle_mirror_optional():
    rois = ["R1", "R2", "R3"]
    df = pd.DataFrame({"roi_source": ["R1", "R1", "R2"], "roi_target": ["R2", "R3", "R3"],
                       "is_diagonal": False, "t": [1.0, 2.0, 3.0]},
                      index=pd.Index(["R1<>R2", "R1<>R3", "R2<>R3"], name="feature_id"))
    asym = matrix_from_features(df, rois, "t")                       # upper only
    assert asym[0, 1] == 1.0 and asym[0, 2] == 2.0 and asym[1, 2] == 3.0
    assert np.isnan(asym[1, 0]) and np.isnan(asym[2, 0]) and np.isnan(asym[2, 1])
    sym = matrix_from_features(df, rois, "t", mirror_pairs=True)     # mirrored
    assert sym[1, 0] == 1.0 and sym[2, 0] == 2.0 and sym[2, 1] == 3.0
    assert np.isnan(np.diag(sym)).all()
    # a pair with the wrong orientation (b before a in roi_names) is refused
    bad = df.copy()
    bad.loc["R1<>R2", ["roi_source", "roi_target"]] = ["R2", "R1"]
    with pytest.raises(VizError, match="R1<>R2.*roi_source"):
        matrix_from_features(bad, rois, "t")


def test_within_ids_fill_diagonal_and_unknown_roi_refused():
    rois = ["G1", "G2", "G3"]
    df = pd.DataFrame({"roi_source": ["G1", "G3"], "roi_target": ["G1", "G3"], "is_diagonal": True,
                       "t": [1.0, 3.0]}, index=pd.Index(["G1->G1", "G3->G3"], name="feature_id"))
    M = matrix_from_features(df, rois, "t")
    assert M[0, 0] == 1.0 and M[2, 2] == 3.0 and np.isnan(M[1, 1])
    assert np.isnan(M[~np.eye(3, dtype=bool)]).all()
    with pytest.raises(VizError, match=r"not in roi_names: \['G3'\]"):
        matrix_from_features(df, ["G1", "G2"], "t")


def test_block_kind_detection_and_mixed_refused():
    assert block_kind(_mu_features()) == "directed"
    pair = pd.DataFrame({"roi_source": ["a"], "roi_target": ["b"]}, index=pd.Index(["a<>b"]))
    assert block_kind(pair) == "pair"
    within_no_flag = pd.DataFrame({"roi_source": ["G"], "roi_target": ["G"]}, index=pd.Index(["G->G"]))
    assert block_kind(within_no_flag) == "within"          # edges_ tables lack is_diagonal
    mixed = pd.concat([pair, within_no_flag])
    with pytest.raises(VizError, match="mixes feature kinds"):
        block_kind(mixed)


def test_planted_effect_is_the_matrix_maximum(artifacts):
    res = read_results(artifacts["mu"])
    rois = roi_names_of(res)
    assert rois == ["R1", "R2", "R3"]
    M = matrix_from_features(res.blocks["ec_offdiag"].features, rois, "t")
    r, c = np.unravel_index(np.nanargmax(M), M.shape)
    assert (rois[r], rois[c]) == ("R1", "R3")          # planted R3->R1 → row R1, col R3
    # the pair blocks project into the upper triangle of the same geometry
    A = matrix_from_features(res.blocks["ec_asym"].features, rois, "t")
    assert np.isnan(np.tril(np.ones((3, 3)))[np.isfinite(A)]).sum() == 0
    assert np.isfinite(A[np.triu_indices(3, k=1)]).all()
    S = matrix_from_features(res.blocks["ec_sym"].features, rois, "t", mirror_pairs=True)
    np.testing.assert_allclose(S[np.triu_indices(3, k=1)], S.T[np.triu_indices(3, k=1)])
    # drawn as the antisymmetric matrix: [b, a] = −[a, b], diagonal NaN, and the planted
    # R3->R1 effect shows as red at [row R1 (target), col R3 (source)] — like ec_offdiag
    A2 = matrix_from_features(res.blocks["ec_asym"].features, rois, "t", mirror_pairs="sign")
    off = ~np.eye(3, dtype=bool)
    np.testing.assert_allclose(A2[off] + A2.T[off], 0.0, atol=1e-12)
    assert np.isnan(np.diag(A2)).all()
    assert A2[0, 2] > 0 and A2[2, 0] < 0


# --- masks --------------------------------------------------------------------------

def test_fwer_mask_shows_only_significant_cells():
    df = _mu_features(seed=1)
    df["p_perm_fwer"] = [0.01, 0.2, 0.049, 0.5, np.nan, 0.9]
    shown = significance_mask(df, "fwer")
    assert shown.tolist() == [True, False, True, False, False, False]
    fig = plot_matrix(df, ["R1", "R2", "R3"], value="t", mask="fwer")
    rgba = fig.axes[0].images[0].get_array()
    grey = np.all(np.isclose(rgba[..., :3], MASKED_GREY, atol=1e-6), axis=-1) & (rgba[..., 3] > 0)
    coloured = (rgba[..., 3] > 0) & ~grey
    assert grey.sum() == 4 and coloured.sum() == 2
    assert (rgba[np.eye(3, dtype=bool), 3] == 0).all()           # no feature → transparent
    with pytest.raises(VizError, match="mask must be one of"):
        significance_mask(df, "bonferroni")


def test_classification_matrix_uses_selection_frequency_as_alpha():
    df = _mu_features(seed=2).drop(columns=["t", "p_fdr", "p_perm_fwer"])
    df["mean_coef"] = [1.0, -1.0, 0.5, np.nan, 0.2, -0.2]
    df["selection_frequency"] = [1.0, 0.5, 0.0, 0.0, 0.25, 1.0]
    fig = plot_matrix(df, ["R1", "R2", "R3"], value="mean_coef", alpha_column="selection_frequency")
    rgba = fig.axes[0].images[0].get_array()
    M = matrix_from_features(df, ["R1", "R2", "R3"], "selection_frequency")
    selected = np.isfinite(M) & (M > 0)
    never = np.isfinite(M) & (M == 0)
    np.testing.assert_allclose(rgba[..., 3][selected], M[selected])        # opacity = frequency
    assert never.sum() == 2
    assert np.all(np.isclose(rgba[never][:, :3], MASKED_GREY, atol=1e-6))  # never selected → grey
    assert (rgba[never][:, 3] == 1.0).all()
    assert (rgba[~np.isfinite(M)][:, 3] == 0).all()                        # no feature → transparent
    with pytest.raises(VizError, match="cannot be combined"):
        plot_matrix(df.assign(p_fdr=0.01), ["R1", "R2", "R3"], value="mean_coef", mask="fdr",
                    alpha_column="selection_frequency")


# --- group strip ------------------------------------------------------------------

def _big_directed(rois, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = [f"{s}->{t}" for s in rois for t in rois if s != t]
    return pd.DataFrame({
        "roi_source": [i.split("->")[0] for i in ids],
        "roi_target": [i.split("->")[1] for i in ids],
        "is_diagonal": False, "t": rng.standard_normal(len(ids)),
        "p_fdr": rng.uniform(size=len(ids)), "p_perm_fwer": rng.uniform(size=len(ids)),
    }, index=pd.Index(ids, name="feature_id"))


def test_group_strip_above_40_rois(tmp_path):
    rois = [f"roi{k:02d}" for k in range(50)]
    labels = ["A", "B", "C"] * 16 + ["A", "B"]                     # interleaved → non-contiguous in file order
    (tmp_path / "g.csv").write_text("\n".join(labels) + "\n")
    grouping = load_roi_groups(tmp_path / "g.csv", rois)
    df = _big_directed(rois)

    fig = plot_matrix(df, rois, value="t", grouping=grouping, order="group")
    ax = fig.axes[0]
    assert len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0         # no tick labels at N > 40
    strips = {a.get_label() for a in fig.axes}
    assert {"group_strip_rows", "group_strip_cols"} <= strips
    perm = group_order(rois, grouping)
    groups_in_order = [grouping.roi_to_group[rois[k]] for k in perm]
    assert groups_in_order == ["A"] * 17 + ["B"] * 17 + ["C"] * 16         # contiguous, first-appearance order
    assert sorted(perm.tolist()) == list(range(50))
    # order="file" keeps identity but still draws the strip
    fig2 = plot_matrix(df, rois, value="t", grouping=grouping, order="file")
    assert {"group_strip_rows", "group_strip_cols"} <= {a.get_label() for a in fig2.axes}
    # small N: tick labels present
    small = plot_matrix(_mu_features(), ["R1", "R2", "R3"], value="t")
    assert [t.get_text() for t in small.axes[0].get_xticklabels()] == ["R1", "R2", "R3"]


def test_pair_block_oriented_by_display_order(tmp_path):
    """Under order='group' every pair sits in the upper triangle of what is drawn,
    with the sign flipped where the group order reversed the pair."""
    rois = ["R1", "R2", "R3", "R4"]
    pairs = [(a, b) for i, a in enumerate(rois) for b in rois[i + 1:]]
    df = pd.DataFrame({"roi_source": [a for a, _ in pairs], "roi_target": [b for _, b in pairs],
                       "is_diagonal": False, "t": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                       "p_fdr": 0.5, "p_perm_fwer": 0.5},
                      index=pd.Index([f"{a}<>{b}" for a, b in pairs], name="feature_id"))
    # groups: R2, R4 → A (shown first); R1, R3 → B
    display = ["R2", "R4", "R1", "R3"]
    M = matrix_from_features(df, rois, "t", display_order=display)
    # R1<>R2 (t=1): R2 is shown before R1 → row R2, col R1, sign flipped
    assert M[1, 0] == -1.0 and np.isnan(M[0, 1])
    # R1<>R3 (t=2): R1 still before R3 → unchanged
    assert M[0, 2] == 2.0 and np.isnan(M[2, 0])
    # R3<>R4 (t=6): R4 shown before R3 → row R4, col R3, flipped
    assert M[3, 2] == -6.0 and np.isnan(M[2, 3])
    # orientation-free columns are moved but not negated
    S = matrix_from_features(df.assign(f=0.25), rois, "f", display_order=display, signed=False)
    assert S[1, 0] == 0.25 and np.isnan(S[0, 1])
    with pytest.raises(VizError, match="permutation of roi_names"):
        matrix_from_features(df, rois, "t", display_order=["R1", "R2"])

    # through plot_matrix: the displayed image is strictly upper-triangular
    (tmp_path / "g.csv").write_text("B\nA\nB\nA\n")
    grouping = load_roi_groups(tmp_path / "g.csv", rois)
    assert grouping.group_names == ["B", "A"]            # first appearance: B (R1) then A (R2)
    fig = plot_matrix(df, rois, value="t", grouping=grouping, order="group")
    rgba = fig.axes[0].images[0].get_array()
    drawn = rgba[..., 3] > 0
    assert drawn.sum() == 6
    assert not drawn[np.tril_indices(4)].any()           # nothing on or below the diagonal
    # mirrored (ec_sym-style) blocks are unaffected: both triangles, no sign flip
    Mm = matrix_from_features(df, rois, "t", display_order=display, mirror_pairs=True)
    assert Mm[0, 1] == 1.0 and Mm[1, 0] == 1.0


def _pair_table(rois, t, seed=0) -> pd.DataFrame:
    pairs = [(a, b) for i, a in enumerate(rois) for b in rois[i + 1:]]
    assert len(t) == len(pairs)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"roi_source": [a for a, _ in pairs], "roi_target": [b for _, b in pairs],
                         "is_diagonal": False, "t": list(t),
                         "p_fdr": rng.uniform(size=len(pairs)), "p_perm_fwer": rng.uniform(size=len(pairs))},
                        index=pd.Index([f"{a}<>{b}" for a, b in pairs], name="feature_id"))


def test_antisymmetric_mirror_fills_both_triangles_with_flipped_sign():
    rois = ["R1", "R2", "R3", "R4"]
    df = _pair_table(rois, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    M = matrix_from_features(df, rois, "t", mirror_pairs="sign")
    assert np.isnan(np.diag(M)).all()
    off = ~np.eye(4, dtype=bool)
    assert np.isfinite(M[off]).all()
    np.testing.assert_allclose(M[off], -M.T[off])                 # M[a, b] == −M[b, a] for every pair
    # a<>b = EC[a->b] − EC[b->a] lands at [row b (target), col a (source)] — the a->b cell of
    # the directed layout — and its negation at [a, b], so the matrix reads like ec_offdiag
    assert M[1, 0] == 1.0 and M[0, 1] == -1.0 and M[3, 2] == 6.0 and M[2, 3] == -6.0
    # an orientation-free column (mask, opacity) mirrors WITHOUT the sign change
    S = matrix_from_features(df.assign(f=0.25), rois, "f", mirror_pairs="sign", signed=False)
    assert S[0, 1] == 0.25 and S[1, 0] == 0.25
    # "copy" is the ec_sym mode; True is an alias for it; None / False leave the lower triangle empty
    C = matrix_from_features(df, rois, "t", mirror_pairs="copy")
    np.testing.assert_allclose(C[off], C.T[off])
    np.testing.assert_allclose(matrix_from_features(df, rois, "t", mirror_pairs=True), C)
    U = matrix_from_features(df, rois, "t", mirror_pairs=None)
    assert np.isnan(U[np.tril_indices(4)]).all()
    with pytest.raises(VizError, match="mirror_pairs must be one of"):
        matrix_from_features(df, rois, "t", mirror_pairs="flip")
    assert pair_mirror("ec_sym") == "copy" and pair_mirror("ec_asym") == "sign" and pair_mirror("fc") is None
    assert SYMMETRIC_PAIR_BLOCKS == ("ec_sym",) and ANTISYMMETRIC_PAIR_BLOCKS == ("ec_asym",)


def test_antisymmetric_matrix_under_group_order_and_mask_mirrors(tmp_path):
    """Under order='group' both triangles are drawn and the sign relation holds after the
    permutation; the FDR mask mirrors without change."""
    rois = ["R1", "R2", "R3", "R4"]
    df = _pair_table(rois, [1.0, -2.0, 3.0, -4.0, 5.0, -6.0])
    df["p_fdr"] = [0.01, 0.5, 0.01, 0.5, 0.5, 0.01]                 # 3 of 6 pairs significant
    (tmp_path / "g.csv").write_text("B\nA\nB\nA\n")
    grouping = load_roi_groups(tmp_path / "g.csv", rois)
    perm = group_order(rois, grouping)
    fig = plot_matrix(df, rois, value="t", mask="fdr", grouping=grouping, order="group", mirror_pairs="sign")
    rgba = fig.axes[0].images[0].get_array()
    drawn = rgba[..., 3] > 0
    assert drawn.sum() == 12                                        # every off-diagonal cell, both triangles
    assert not drawn[np.eye(4, dtype=bool)].any()
    grey = np.all(np.isclose(rgba[..., :3], MASKED_GREY, atol=1e-6), axis=-1) & drawn
    assert grey.sum() == 6 and (grey == grey.T).all()               # 3 masked pairs × 2 cells, mirrored
    # the coloured cells: [i, j] red ⇔ [j, i] blue (sign flipped after permutation)
    M = matrix_from_features(df, rois, "t", mirror_pairs="sign")[np.ix_(perm, perm)]
    off = ~np.eye(4, dtype=bool)
    np.testing.assert_allclose(M[off] + M.T[off], 0.0, atol=1e-12)
    for i, j in zip(*np.where(drawn & ~grey)):
        r, b = rgba[i, j, 0], rgba[i, j, 2]
        assert (r > b) == (M[i, j] > 0)
    assert "antisymmetric" in fig.axes[0].get_title()
    # under the strip the axis labels live on the strip axes, not the matrix axes
    strips = {a.get_label(): a for a in fig.axes}
    assert fig.axes[0].get_ylabel() == "" and strips["group_strip_rows"].get_ylabel() == "target ROI"
    assert strips["group_strip_cols"].get_xlabel() == "source ROI"
    # without a strip the labels are on the matrix axes
    plain = plot_matrix(df, rois, value="t", mirror_pairs="sign")
    assert plain.axes[0].get_ylabel() == "target ROI"


def test_group_strip_refuses_more_than_20_groups_and_group_order_needs_grouping(tmp_path):
    rois = [f"r{k}" for k in range(21)]
    (tmp_path / "g.csv").write_text("\n".join(f"g{k}" for k in range(21)) + "\n")
    grouping = load_roi_groups(tmp_path / "g.csv", rois)
    with pytest.raises(VizError, match="21 groups exceed the 20"):
        plot_matrix(_big_directed(rois), rois, value="t", grouping=grouping)
    with pytest.raises(VizError, match="order='group' needs a grouping"):
        plot_matrix(_mu_features(), ["R1", "R2", "R3"], value="t", order="group")


# --- each figure function: returns a Figure, right axes count, tolerates documented gaps ----

def test_null_histograms():
    null = np.random.default_rng(0).standard_normal(50)
    fig = plot_null_histogram(null, 2.0, label="max |t|", threshold=1.5)
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    assert fig.axes[0].get_title() == "max |t|"
    fig = plot_null_histogram(null, 2.0, label="bac", p=0.02)
    assert "p = 0.02" in fig.axes[0].get_title()
    fig = plot_null_histograms([{"null": null, "observed": 0.7, "label": "bac", "p": 0.1},
                                {"null": null, "observed": 0.8, "label": "auc", "p": 0.1}])
    assert len(fig.axes) == 2
    with pytest.raises(VizError, match="no finite values"):
        plot_null_histogram(np.array([np.nan, np.nan]), 1.0, label="x")


def test_reliability_effect_tiers_and_all_nan_reliability():
    df = _mu_features(seed=3)
    df["p_perm_fwer"] = [0.01, 0.5, 0.5, 0.5, 0.5, 0.5]
    df["p_fdr"] = [0.01, 0.01, 0.5, 0.5, 0.5, np.nan]
    assert significance_tier(df).tolist() == ["fwer", "fdr", "none", "none", "none", "none"]
    fig = plot_reliability_effect(df)
    assert isinstance(fig, Figure) and len(fig.axes) == 2          # scatter + twin ceiling axis
    assert len(fig.axes[0].collections) == 3                       # one scatter per tier present
    df["reliability_icc_c"] = np.nan                               # block without a split half
    fig = plot_reliability_effect(df)
    assert len(fig.axes[0].collections) == 0
    assert any("NaN reliability" in t.get_text() for t in fig.axes[0].texts)
    single = df.iloc[:1].assign(reliability_icc_c=0.5)             # P = 1
    assert isinstance(plot_reliability_effect(single), Figure)


def test_cv_folds_strip_drops_nan_auc():
    folds = pd.DataFrame({"fold_id": range(4), "bac": [0.5, 1.0, 0.5, 1.0], "auc": [1.0, np.nan, 0.5, 1.0]})
    fig = plot_cv_folds(folds, {"bac": 0.75, "auc": 0.8})
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    assert any("1 NaN fold" in t.get_text() for t in fig.axes[0].texts)
    with pytest.raises(VizError, match="pooled metrics lack 'auc'"):
        plot_cv_folds(folds, {"bac": 0.75})


def test_tuning_curve_handles_none_top_k_and_annotates_choices():
    sweep = pd.DataFrame({"top_k": [5, 5, None, None], "C": [0.1, 1.0, 0.1, 1.0],
                          "bac": [0.6, 0.7, 0.8, 0.9]})
    nested = pd.DataFrame({"chosen_top_k": [5, 56, 56], "chosen_C": [1.0, 1.0, 0.1]})
    fig = plot_tuning_curve(sweep, nested, {"bac": 0.75}, n_features=56)
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    ax = fig.axes[0]
    assert len(ax.lines) >= 2 + 2                                  # two C lines + chance + nested
    assert [t.get_text() for t in ax.get_xticklabels()] == ["5", "all (56)"]
    assert sorted(a.get_text() for a in ax.texts) == ["×1", "×1", "×1"]
    with pytest.raises(VizError, match="NaN top_k"):
        plot_tuning_curve(sweep)
    with pytest.raises(VizError, match="sweep table is empty"):
        plot_tuning_curve(sweep.iloc[:0])


def test_within_bars(artifacts):
    res = read_results(artifacts["mu_grouped"])
    feats = res.blocks["ec_within"].features
    fig = plot_within_bars(feats)
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == feats["roi_source"].tolist()
    assert len(ax.patches) >= len(feats)
    fig = plot_within_bars(feats, value="mean_diff")               # CI bars
    assert len(fig.axes[0].containers) >= 1
    with pytest.raises(VizError, match="not a within block"):
        plot_within_bars(res.blocks["ec_offdiag"].features)


def test_nbs_component_figure_and_empty_components(artifacts):
    res = read_results(artifacts["nbs"])
    blk = res.blocks["ec_offdiag"]
    rois = roi_names_of(res)
    if blk.components.empty:
        pytest.skip("fixture produced no component; the empty path is covered below")
    fig = plot_nbs_component(blk.edges, blk.components, rois, component_id=int(blk.components["component_id"].iloc[0]))
    assert isinstance(fig, Figure)
    title = fig.axes[0].get_title()
    assert "extent" in title and "p_fwer" in title
    rgba = fig.axes[0].images[0].get_array()
    in_comp = (blk.edges["component_id"] == blk.components["component_id"].iloc[0]) & blk.edges["suprathreshold"]
    assert (rgba[..., 3] > 0).sum() == int(in_comp.sum())          # only the component's edges are drawn
    with pytest.raises(VizError, match="component_id 99 not in components"):
        plot_nbs_component(blk.edges, blk.components, rois, component_id=99)
    # empty components table → a figure saying so
    fig = plot_nbs_component(blk.edges, blk.components.iloc[:0], rois)
    assert isinstance(fig, Figure) and any("no NBS component" in t.get_text() for t in fig.axes[0].texts)


# --- direction_pairs ---------------------------------------------------------------

def test_paired_contrasts_generic():
    rows = [PairedRow("a → b", 1.0, 0.5, 1.5, -0.5, -1.0, 0.0, "fwer"),
            PairedRow("c → d", 0.2, -0.1, 0.5, 0.1, -0.2, 0.4, "none"),
            PairedRow("e → f", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, "fdr")]
    fig = plot_paired_contrasts(rows, series_labels=("a → b", "b → a"))
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a → b **", "c → d", "e → f *"]
    assert len(ax.containers) == 2                                   # one errorbar container per series
    assert any("NaN" in t.get_text() for t in ax.texts)
    with pytest.raises(VizError, match="no rows"):
        plot_paired_contrasts([])
    with pytest.raises(VizError, match="unknown tier"):
        plot_paired_contrasts([PairedRow("x", 0, 0, 0, 0, 0, 0, "bonferroni")])


def test_direction_pairs_from_artifact(artifacts):
    res = read_results(artifacts["mu"])
    asym, off = res.blocks["ec_asym"].features, res.blocks["ec_offdiag"].features
    rows, ids, fell_back = direction_pair_rows(asym, off, n_top=None)
    # the pool is the FDR-significant set (the planted R3->R1 pair), or every pair on fallback
    pool = asym if fell_back else asym[asym["p_fdr"] < 0.05]
    assert len(asym) == 3 and 1 <= len(pool) <= 3
    assert len(rows) == len(pool)                                    # n_top=None → the whole pool
    for n in (1, 2, 25):
        rows_n, ids_n, _ = direction_pair_rows(asym, off, n_top=n)
        assert len(rows_n) == min(n, len(pool)) and ids_n == ids[:n]   # rows == min(N, #pairs)
    # sorted by asym |t|
    assert ids == pool["t"].abs().sort_values(ascending=False, kind="stable").index.tolist()
    tier = significance_tier(asym)
    for row, fid in zip(rows, ids):
        a, b = asym.loc[fid, "roi_source"], asym.loc[fid, "roi_target"]
        assert row.label == f"{a} → {b}"
        assert row.x1 == off.loc[f"{a}->{b}", "mean_diff"]            # dot 1 = directed a->b
        assert row.x2 == off.loc[f"{b}->{a}", "mean_diff"]            # dot 2 = directed b->a
        assert (row.lo1, row.hi1) == (off.loc[f"{a}->{b}", "mean_diff_ci_low"], off.loc[f"{a}->{b}", "mean_diff_ci_high"])
        assert row.tier == tier[fid]
    fig = plot_direction_pairs(asym, off, n_top=None, title="t")
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    stars = {"none": "", "fdr": "*", "fwer": "**"}
    assert labels == [f"{r.label} {stars[r.tier]}".rstrip() for r in rows]
    title = fig.axes[0].get_title()
    assert ("no pair is FDR-significant" in title) == fell_back
    # a missing directed feature is a hard error naming the pair
    a, b = asym.loc[ids[0], "roi_source"], asym.loc[ids[0], "roi_target"]
    with pytest.raises(VizError, match=rf"pair '{a}<>{b}' has no directed feature \['{b}->{a}'\]"):
        direction_pair_rows(asym, off.drop(index=f"{b}->{a}"), n_top=None)
    with pytest.raises(VizError, match="not a directed block"):
        direction_pair_rows(asym, asym)
    with pytest.raises(VizError, match="n_top must be"):
        direction_pair_rows(asym, off, n_top=0)


def test_direction_pairs_fallback_and_truncation():
    rois = ["R1", "R2", "R3"]
    asym = _pair_table(rois, [0.5, -3.0, 1.0])
    asym["p_fdr"] = 0.5                                              # nothing significant → fallback
    asym["p_perm_fwer"] = 0.5
    off = _mu_features(rois=rois).assign(mean_diff=1.0, mean_diff_ci_low=0.5, mean_diff_ci_high=1.5)
    rows, ids, fell_back = direction_pair_rows(asym, off, n_top=2)
    assert fell_back and ids == ["R1<>R3", "R2<>R3"]                 # top-2 by |t| overall
    fig = plot_direction_pairs(asym, off, n_top=2)
    assert "no pair is FDR-significant" in fig.axes[0].get_title()
    assert truncate_label("x" * 30) == "x" * 30
    assert truncate_label("x" * 31) == "x" * 29 + "…" and len(truncate_label("x" * 80)) == 30


def test_direction_pairs_offered_only_with_both_blocks(artifacts, tmp_path):
    import shutil
    res = read_results(artifacts["mu"])
    assert "direction_pairs" in [s.name for s in offered_figures(res, "ec_asym")]
    assert "direction_pairs" not in [s.name for s in offered_figures(res, "ec_sym")]   # pair kind, wrong block
    assert "direction_pairs" not in [s.name for s in offered_figures(res, "ec_offdiag")]
    # the same run without its ec_offdiag tables does not offer the figure
    d = tmp_path / "no_offdiag"
    shutil.copytree(artifacts["mu"], d)
    for f in d.glob("*_ec_offdiag.parquet"):
        f.unlink()
    res2 = read_results(d)
    assert "ec_offdiag" not in res2.blocks
    assert "direction_pairs" not in [s.name for s in offered_figures(res2, "ec_asym")]
    paths = render_run(d, out_dir=tmp_path / "out")
    assert not any(p.name.endswith("direction_pairs.png") for p in paths)


# --- registry + render_run -------------------------------------------------------

EXPECTED = {
    "mu": {"ec_offdiag": ["matrix_t_fdr", "matrix_t_fwer", "reliability_effect", "null_max_abs_t"],
           "ec_asym": ["matrix_t_fdr", "matrix_t_fwer", "reliability_effect", "null_max_abs_t",
                       "direction_pairs"],
           "ec_sym": ["matrix_t_fdr", "matrix_t_fwer", "reliability_effect", "null_max_abs_t"],
           "fc": ["matrix_t_fdr", "matrix_t_fwer", "reliability_effect", "null_max_abs_t"]},
    "mu_grouped": {"ec_offdiag": ["matrix_t_fdr", "matrix_t_fwer", "reliability_effect", "null_max_abs_t"],
                   "ec_within": ["within_bars", "reliability_effect", "null_max_abs_t"]},
    "clf": {"ec_offdiag": ["cv_folds", "null_bac_auc", "coef_matrix"],
            "fc": ["cv_folds", "null_bac_auc", "coef_matrix"]},
    "nbs": {"ec_offdiag": ["component_top", "null_max_stat"], "fc": ["component_top", "null_max_stat"]},
    "tune": {"ec_offdiag": ["tuning_curve"], "fc": ["tuning_curve"]},
}


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_render_run_writes_every_offered_figure(artifacts, key, tmp_path):
    res = read_results(artifacts[key])
    analysis = res.manifest["analysis"]
    for block, names in EXPECTED[key].items():
        assert [s.name for s in offered_figures(res, block)] == names
    paths = render_run(artifacts[key], out_dir=tmp_path / key)
    expected = [tmp_path / key / f"{analysis}__{b}__{n}.png"
                for b in res.blocks for n in EXPECTED[key][b]]          # reader order (alphabetical)
    assert paths == expected
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)


def test_render_run_defaults_to_figures_folder_and_svg(artifacts):
    paths = render_run(artifacts["tune"], fmt="svg")
    assert all(p.parent == artifacts["tune"] / "figures" and p.suffix == ".svg" for p in paths)
    assert len(paths) == 2


def test_render_run_with_group_file_and_grouped_refusal(artifacts, tmp_path):
    (tmp_path / "g.csv").write_text("A\nA\nB\n")
    paths = render_run(artifacts["mu"], out_dir=tmp_path / "out", grouping=tmp_path / "g.csv")
    assert len(paths) == 17
    assert (tmp_path / "out" / "mass_univariate_2group__ec_asym__direction_pairs.png").is_file()
    assert is_grouped(read_results(artifacts["mu_grouped"])) and not is_grouped(read_results(artifacts["mu"]))
    with pytest.raises(VizError, match="already grouped"):
        render_run(artifacts["mu_grouped"], out_dir=tmp_path / "out2", grouping=tmp_path / "g.csv")
    (tmp_path / "bad.csv").write_text("A\nB\n")                    # wrong ROI count → loader error
    with pytest.raises(Exception, match="2 group labels but the bundle has 3"):
        render_run(artifacts["mu"], out_dir=tmp_path / "out3", grouping=tmp_path / "bad.csv")


def test_render_run_unknown_analysis_raises(artifacts, tmp_path):
    import json
    import shutil
    d = tmp_path / "weird"
    shutil.copytree(artifacts["tune"], d)
    m = json.loads((d / "manifest.json").read_text())
    m["analysis"] = "survival_cox"          # (was "regression_continuous" until that became a real analysis)
    (d / "manifest.json").write_text(json.dumps(m))
    from bcx_analyze.core.results import ResultsError
    with pytest.raises(ResultsError, match="unknown analysis 'survival_cox'"):   # read_results refuses it (R143)
        render_run(d, out_dir=tmp_path / "out")


def test_registry_shape():
    assert set(FIGURES) == {"mass_univariate_2group", "classification_2group", "nbs_2group",
                            "classification_tuning", "plsc", "regression_continuous", "regression_cv"}
    for analysis, specs in FIGURES.items():
        names = [s.name for s in specs]
        assert len(names) == len(set(names)), analysis
        for s in specs:
            assert all(":" in r for r in s.requires), (analysis, s.name)


# --- cross-validated regression (results format §3.13) -------------------------------------------

def _cv_run(tmp_path, blocks, name="cv"):
    from bcx_analyze.core.results import write_results
    return write_results(tmp_path / "r", name, {"analysis": "regression_cv", "run_id": name,
                                                "source_bundles": None}, blocks)


def test_cv_regression_figures_render_from_a_synthetic_run(tmp_path):
    """Every regression_cv figure renders; names = <analysis>__<block>__<figure>(_<outcome>).<fmt>."""
    from test_results import cv_block
    path = _cv_run(tmp_path, {"ec": cv_block(), "ec_self": cv_block(within=True, outcomes=("out_a",))})
    res = read_results(path)
    assert [s.name for s in offered_figures(res, "ec")] == ["r2_repeats", "null_r2_mean", "predicted_observed",
                                                           "pattern_matrix"]
    assert [s.name for s in offered_figures(res, "ec_self")] == ["r2_repeats", "null_r2_mean",
                                                                "predicted_observed", "pattern_bars"]
    paths = render_run(path, out_dir=tmp_path / "fig")
    a = "regression_cv"
    assert [p.name for p in paths] == (
        [f"{a}__ec__{f}.png" for f in ("r2_repeats", "null_r2_mean", "predicted_observed",
                                       "pattern_matrix_out_a", "pattern_matrix_out_b")]
        + [f"{a}__ec_self__{f}.png" for f in ("r2_repeats", "null_r2_mean", "predicted_observed",
                                              "pattern_bars_out_a")])
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)
    from bcx_analyze.connectivity.viz import _draw_pattern_bars, _draw_pattern_matrix, cv_roi_names
    assert cv_roi_names(res) == ["R0", "R1", "R2", "R3"]                  # from the features, no bundle
    fig = _draw_pattern_matrix(res, "ec", None, "file", outcome="out_b")
    assert "Haufe pattern for out_b (descriptive — no p values)" in fig.axes[0].get_title()
    assert "opacity = selection_frequency (grey = never selected)" in fig.axes[0].get_title()
    bars = _draw_pattern_bars(res, "ec_self", None, "file", outcome="out_a")
    assert "descriptive — no p values" in bars.axes[0].get_title()
    assert "higher predicted out_a" in bars.axes[0].get_title()


def test_cv_figures_from_the_runner_without_roi_geometry(tmp_path):
    """A real run on derived features with the default feature_meta: the CV figures render, the pattern
    figures are skipped with a warning (no feature can be placed on a matrix)."""
    from test_cvregress_run import _run, _study
    features, halves, table = _study()
    res = _run(tmp_path, features, halves, table)
    with pytest.warns(UserWarning, match="no pattern figure — the features carry no ROI geometry"):
        paths = render_run(res.path, out_dir=tmp_path / "fig")
    assert sorted(p.name for p in paths) == sorted(
        f"regression_cv__{b}__{f}.png" for b in ("ec", "fc") for f in ("r2_repeats", "null_r2_mean",
                                                                        "predicted_observed"))
    with pytest.raises(VizError, match="no block carries ROI geometry"):
        render_run(res.path, out_dir=tmp_path / "fig2", grouping=tmp_path / "g.csv")


def test_cv_predicted_observed_skips_an_empty_predictions_table(tmp_path):
    from test_results import cv_block
    blk = cv_block()
    blk.predictions = blk.predictions.iloc[0:0]
    path = _cv_run(tmp_path, {"ec": blk})
    with pytest.warns(UserWarning, match="predicted_observed skipped — no rows in predictions"):
        paths = render_run(path, out_dir=tmp_path / "fig")
    assert not any("predicted_observed" in p.name for p in paths)
    assert "regression_cv__ec__r2_repeats.png" in {p.name for p in paths}


def test_cv_pattern_matrix_with_a_group_file_and_odd_outcome_names(tmp_path):
    from test_results import cv_block
    path = _cv_run(tmp_path, {"ec": cv_block(outcomes=("score (t1)", "score/t2"))})
    (tmp_path / "g.csv").write_text("A\nA\nB\nB\n")
    names = {p.name for p in render_run(path, out_dir=tmp_path / "fig", grouping=tmp_path / "g.csv")}
    assert {"regression_cv__ec__pattern_matrix_score-t1.png", "regression_cv__ec__pattern_matrix_score-t2.png"} <= names
    clash = _cv_run(tmp_path, {"ec": cv_block(outcomes=("a b", "a/b"))}, name="clash")
    with pytest.raises(VizError, match="collide as file names"):
        render_run(clash, out_dir=tmp_path / "fig2")


def test_core_cv_figures():
    from test_results import cv_block
    blk = cv_block(n_repeats=4)
    fig = plot_cv_r2(blk.cv_metrics, blk.cv_summary, title="t")
    ax = fig.axes[0]
    assert [x.get_text() for x in ax.get_xticklabels()] == ["out_a", "out_b"]
    assert any(line.get_ydata()[0] == 0.0 for line in ax.get_lines())        # the 0 line
    fig = plot_predicted_observed(blk.predictions, blk.cv_summary)
    assert len(fig.axes) == 2
    s = blk.cv_summary.set_index("outcome")
    assert fig.axes[0].get_title().startswith(f"out_a: r = {s.loc['out_a', 'r_mean']:.3f}, "
                                              f"R² = {s.loc['out_a', 'r2_mean']:.3f}")
    assert "means over 4 repeat(s); points pooled" in fig.axes[1].get_title()
    with pytest.raises(VizError, match="missing column"):
        plot_cv_r2(blk.cv_metrics.drop(columns="r2"), blk.cv_summary)
