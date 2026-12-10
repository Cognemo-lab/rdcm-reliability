"""Tests for D13 structural ROI-group averaging (loader, transform, blocks, runners)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    BLOCKS,
    WITHIN_BLOCKS,
    ClassificationSettings,
    GroupingError,
    MassUnivSettings,
    NbsError,
    NbsSettings,
    TuningSettings,
    assemble_two_group,
    group_bundle,
    load_roi_groups,
    load_roi_set,
    pair_transform,
    roi_pairs,
    run_classification,
    run_classification_tuning,
    run_mass_univariate,
    run_nbs,
)
from bcx_analyze.connectivity.grouping import _matrices_to_vectors, _vectors_to_matrices
from bcx_analyze.core.reliability import per_condition_reliability
from test_massuniv_run import ALL_MATRICES, LABEL, _write_bundle, conn_labels

ROIS4 = ["A", "B", "C", "D"]


# --- helpers ------------------------------------------------------------------

def _group_file(tmp_path: Path, name: str, lines: list[str]) -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return p


def _to_vectors(A: np.ndarray) -> np.ndarray:
    """``[S, N, N]`` with ``A[s, i, j] = A(i, j)`` → column-major ``[S, N²]`` (col k = j·N + i)."""
    S, N, _ = A.shape
    return A.transpose(0, 2, 1).reshape(S, N * N)


def _bundle_from_matrices(tmp_path: Path, folder: str, mats: dict[str, np.ndarray], rois, subs=None):
    """Write + load a bundle from ``{key: [S, N, N]}`` matrices (missing keys copy ``ec``)."""
    S = mats["ec"].shape[0]
    subs = subs or [f"Subject{i:03d}" for i in range(S)]
    base = {key: _to_vectors(mats.get(key, mats["ec"])) for key in ALL_MATRICES}
    _write_bundle(tmp_path / folder / "export", subs, base, rois=rois)
    return load_roi_set(tmp_path / folder, LABEL)


def _known_matrix(diag: float = 0.0) -> np.ndarray:
    """One subject, 4 ROIs: ``A(i, j) = 10·i + j`` off the diagonal, ``diag`` on it."""
    A = np.array([[10.0 * i + j for j in range(4)] for i in range(4)])[None]
    A[0, np.arange(4), np.arange(4)] = diag
    return A


# --- loader ---------------------------------------------------------------------

def test_single_column_happy_path(tmp_path):
    p = _group_file(tmp_path, "g.csv", [" X", "X ", "Y", "Y"])
    g = load_roi_groups(p, ROIS4)
    assert g.group_names == ["X", "Y"] and g.K == 2
    assert g.roi_to_group == {"A": "X", "B": "X", "C": "Y", "D": "Y"}
    assert g.sizes == {"X": 2, "Y": 2}
    assert g.source == str(p)
    M = g.membership(ROIS4)
    np.testing.assert_array_equal(M, [[1, 0], [1, 0], [0, 1], [0, 1]])
    # membership follows the roi_names order it is asked for
    np.testing.assert_array_equal(g.membership(["D", "A", "C", "B"]), [[0, 1], [1, 0], [0, 1], [1, 0]])


def test_group_order_is_first_appearance(tmp_path):
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["Y", "X", "Y", "X"]), ROIS4)
    assert g.group_names == ["Y", "X"]
    assert g.roi_to_group == {"A": "Y", "B": "X", "C": "Y", "D": "X"}


def test_single_column_length_mismatch_names_both_counts(tmp_path):
    p = _group_file(tmp_path, "g.csv", ["X", "X", "Y"])
    with pytest.raises(GroupingError, match=r"3 group labels but the bundle has 4 ROIs"):
        load_roi_groups(p, ROIS4)
    # a header-looking first line is NOT special-cased: it is just a wrong count
    p = _group_file(tmp_path, "h.csv", ["group", "X", "X", "Y", "Y"])
    with pytest.raises(GroupingError, match=r"5 group labels but the bundle has 4 ROIs"):
        load_roi_groups(p, ROIS4)


def test_blank_line_refused(tmp_path):
    with pytest.raises(GroupingError, match=r"line 3 is blank"):
        load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "", "Y", "Y"]), ROIS4)
    with pytest.raises(GroupingError, match=r"line 2 is blank"):
        load_roi_groups(_group_file(tmp_path, "w.csv", ["X", "   ", "Y", "Y"]), ROIS4)


def test_missing_file_and_empty_file_refused(tmp_path):
    with pytest.raises(GroupingError, match="not found"):
        load_roi_groups(tmp_path / "nope.csv", ROIS4)
    (tmp_path / "empty.csv").write_text("")
    with pytest.raises(GroupingError, match="empty"):
        load_roi_groups(tmp_path / "empty.csv", ROIS4)


def test_two_column_by_name_happy_path(tmp_path):
    # scrambled row order, quoted comma-containing ROI name, first-appearance group order
    rois = ["Left Cortex, sup", "B", "C", "D"]
    p = _group_file(tmp_path, "g.csv", [
        "roi_name,group", "D, Y", "\"Left Cortex, sup\",X", "C,Y", "B,X",
    ])
    g = load_roi_groups(p, rois)
    assert g.group_names == ["Y", "X"]                       # file order, not roi_names order
    assert g.roi_to_group == {"Left Cortex, sup": "X", "B": "X", "C": "Y", "D": "Y"}
    assert g.sizes == {"Y": 2, "X": 2}
    np.testing.assert_array_equal(g.membership(rois), [[0, 1], [0, 1], [1, 0], [1, 0]])


@pytest.mark.parametrize("variant", ["single", "by_name"])
def test_utf8_bom_from_excel_is_ignored(tmp_path, variant):
    # Excel's "CSV UTF-8" starts the file with a byte-order mark. Read as text it would glue
    # onto the first label (a spurious extra group) or the header (a header error).
    lines = ["X", "X", "Y", "Y"] if variant == "single" else ["roi_name,group", "A,X", "B,X", "C,Y", "D,Y"]
    p = tmp_path / "bom.csv"
    p.write_bytes(b"\xef\xbb\xbf" + ("\r\n".join(lines) + "\r\n").encode("utf-8"))
    g = load_roi_groups(p, ROIS4)
    assert g.group_names == ["X", "Y"] and g.K == 2
    assert g.roi_to_group == {"A": "X", "B": "X", "C": "Y", "D": "Y"}


def test_two_column_refusals(tmp_path):
    with pytest.raises(GroupingError, match="absent from the file"):
        load_roi_groups(_group_file(tmp_path, "m.csv", ["roi_name,group", "A,X", "B,X", "C,Y"]), ROIS4)
    with pytest.raises(GroupingError, match="more than once"):
        load_roi_groups(_group_file(tmp_path, "d.csv", ["roi_name,group", "A,X", "A,X", "B,X", "C,Y", "D,Y"]), ROIS4)
    with pytest.raises(GroupingError, match="header"):
        load_roi_groups(_group_file(tmp_path, "h.csv", ["roi,grp", "A,X", "B,X", "C,Y", "D,Y"]), ROIS4)
    with pytest.raises(GroupingError, match="empty roi_name or group"):
        load_roi_groups(_group_file(tmp_path, "e.csv", ["roi_name,group", "A,X", "B,", "C,Y", "D,Y"]), ROIS4)
    with pytest.raises(GroupingError, match="3 columns"):
        load_roi_groups(_group_file(tmp_path, "t.csv", ["a,b,c", "A,X,1"]), ROIS4)


def test_two_column_extra_names_ignored_and_counted(tmp_path):
    # an atlas file listing parcels pipeline 1 dropped at setup (more names in the file than ROIs)
    p = _group_file(tmp_path, "x.csv", [
        "roi_name,group", "E,Z", "A,X", "B,X", "Gone1,W", "C,Y", "D,Y", "Gone2,Z",
    ])
    g = load_roi_groups(p, ROIS4)
    assert g.n_extra_names == 3
    assert g.roi_to_group == {"A": "X", "B": "X", "C": "Y", "D": "Y"}
    # groups with no bundle ROI vanish; order = first appearance among the bundle's ROIs
    assert g.group_names == ["X", "Y"] and g.sizes == {"X": 2, "Y": 2}
    np.testing.assert_array_equal(g.membership(ROIS4), [[1, 0], [1, 0], [0, 1], [0, 1]])
    # echoed into meta.grouping
    rng = np.random.default_rng(6)
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": rng.standard_normal((3, 4, 4))}, ROIS4)
    assert group_bundle(lo, g).meta["grouping"]["n_extra_names"] == 3
    # a bundle ROI missing from the file is still refused, even with extras present
    with pytest.raises(GroupingError, match=r"1 bundle ROI\(s\).*absent from the file.*'D'"):
        load_roi_groups(_group_file(tmp_path, "m.csv", ["roi_name,group", "A,X", "B,X", "C,Y", "E,Y"]), ROIS4)
    # repeats are still refused, extra names included
    with pytest.raises(GroupingError, match="more than once"):
        load_roi_groups(_group_file(tmp_path, "r.csv", ["roi_name,group", "A,X", "B,X", "C,Y", "D,Y", "E,Y", "E,Y"]), ROIS4)


# --- the transform ---------------------------------------------------------------

def test_column_major_round_trip():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((3, 5, 5))
    v = _to_vectors(A)
    np.testing.assert_array_equal(_vectors_to_matrices(v, 5), A)
    np.testing.assert_array_equal(_matrices_to_vectors(_vectors_to_matrices(v, 5)), v)
    # and the bundle's label convention: column "j->i" holds A(i, j)
    labels = conn_labels([f"R{k}" for k in range(5)])
    df = pd.DataFrame(v, columns=labels)
    assert df.loc[0, "R3->R1"] == A[0, 1, 3]


def test_averaging_identities_two_groups(tmp_path):
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": _known_matrix()}, ROIS4)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"]), ROIS4)
    gb = group_bundle(lo, g)
    ec = gb.matrices["ec"]
    assert list(ec.columns) == ["X->X", "X->Y", "Y->X", "Y->Y"] == gb.conn_labels
    assert ec.loc["Subject000", "X->X"] == pytest.approx((1 + 10) / 2)            # A(0,1), A(1,0)
    assert ec.loc["Subject000", "Y->Y"] == pytest.approx((23 + 32) / 2)          # A(2,3), A(3,2)
    assert ec.loc["Subject000", "X->Y"] == pytest.approx((20 + 21 + 30 + 31) / 4)  # target Y, source X
    assert ec.loc["Subject000", "Y->X"] == pytest.approx((2 + 3 + 12 + 13) / 4)    # target X, source Y


def test_roi_diagonal_never_leaks(tmp_path):
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"]), ROIS4)
    clean = group_bundle(_bundle_from_matrices(tmp_path, "clean", {"ec": _known_matrix(0.0)}, ROIS4), g)
    huge = group_bundle(_bundle_from_matrices(tmp_path, "huge", {"ec": _known_matrix(1e9)}, ROIS4), g)
    for key in ALL_MATRICES:
        pd.testing.assert_frame_equal(clean.matrices[key], huge.matrices[key])


def test_singleton_group_diagonal_is_nan(tmp_path):
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": _known_matrix()}, ROIS4)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "Y", "Y", "Y"]), ROIS4)
    ec = group_bundle(lo, g).matrices["ec"]
    assert np.isnan(ec.loc["Subject000", "X->X"])
    assert ec.loc["Subject000", "Y->Y"] == pytest.approx((12 + 13 + 21 + 23 + 31 + 32) / 6)
    assert ec.loc["Subject000", "X->Y"] == pytest.approx((10 + 20 + 30) / 3)      # A(1,0), A(2,0), A(3,0)
    assert ec.loc["Subject000", "Y->X"] == pytest.approx((1 + 2 + 3) / 3)


def test_nan_propagates_and_all_nan_row_stays_all_nan(tmp_path):
    rng = np.random.default_rng(1)
    A = rng.standard_normal((2, 4, 4))
    A[1] = np.nan                       # unavailable subject
    A[0, 2, 0] = np.nan                 # one sporadic missing edge C<-A
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": A}, ROIS4)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"]), ROIS4)
    ec = group_bundle(lo, g).matrices["ec"]
    assert ec.loc["Subject001"].isna().all()
    assert np.isnan(ec.loc["Subject000", "X->Y"])            # touches A(2,0)
    assert np.isfinite(ec.loc["Subject000", ["X->X", "Y->X", "Y->Y"]]).all()


def test_symmetric_fc_stays_symmetric(tmp_path):
    rng = np.random.default_rng(2)
    R = rng.standard_normal((3, 6, 6))
    fc = (R + R.transpose(0, 2, 1)) / 2
    fc[:, np.arange(6), np.arange(6)] = 1.0
    rois = [f"R{k}" for k in range(6)]
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": R, "fc": fc}, rois)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["P", "Q", "P", "Q", "S", "S"]), rois)
    gfc = group_bundle(lo, g).matrices["fc"]
    for a in g.group_names:
        for b in g.group_names:
            np.testing.assert_allclose(gfc[f"{a}->{b}"], gfc[f"{b}->{a}"])
    assert not np.isnan(gfc.to_numpy()).any()


def test_linearity_pair_transform_commutes_with_grouping(tmp_path):
    """asym/sym of the grouped bundle == group-mean of the ROI-pair asyms/syms."""
    rng = np.random.default_rng(3)
    N = 7
    rois = [f"R{k}" for k in range(N)]
    labels = ["P", "Q", "P", "S", "Q", "S", "P"]       # interleaved, so pair orientation matters
    A = rng.standard_normal((4, N, N))
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": A}, rois)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", labels), rois)
    gb = group_bundle(lo, g)
    gpos = {name: k for k, name in enumerate(g.group_names)}

    roi_asym = pair_transform(lo.matrices["ec"], rois, "asym")
    roi_sym = pair_transform(lo.matrices["ec"], rois, "sym")
    grp_asym = pair_transform(gb.matrices["ec"], g.group_names, "asym")
    grp_sym = pair_transform(gb.matrices["ec"], g.group_names, "sym")

    for ga, gbb in roi_pairs(g.group_names):
        asym_terms, sym_terms = [], []
        for a, b in roi_pairs(rois):
            ta, tb = g.roi_to_group[a], g.roi_to_group[b]
            if {ta, tb} != {ga, gbb}:
                continue
            sign = 1.0 if (gpos[ta], gpos[tb]) == (gpos[ga], gpos[gbb]) else -1.0
            asym_terms.append(sign * roi_asym[f"{a}<>{b}"])
            sym_terms.append(roi_sym[f"{a}<>{b}"])
        np.testing.assert_allclose(grp_asym[f"{ga}<>{gbb}"], np.mean(asym_terms, axis=0))
        np.testing.assert_allclose(grp_sym[f"{ga}<>{gbb}"], np.mean(sym_terms, axis=0))


def test_halves_transformed_identically_and_reliability_runs(tmp_path):
    rng = np.random.default_rng(4)
    N, S = 6, 10
    rois = [f"R{k}" for k in range(N)]
    base = rng.standard_normal((S, N, N))
    mats = {"ec": base, "a1": base, "a2": base + 0.1 * rng.standard_normal((S, N, N)),
            "fc": base, "fc1": base, "fc2": base}
    lo = _bundle_from_matrices(tmp_path, "low", mats, rois)
    hi = _bundle_from_matrices(tmp_path, "high", {k: v + 0.2 for k, v in mats.items()}, rois)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["P", "P", "Q", "Q", "Q", "S"]), rois)
    glo, ghi = group_bundle(lo, g), group_bundle(hi, g)

    # a1 == ec on disk ⇒ grouped a1 == grouped ec (one code path, linear transform)
    pd.testing.assert_frame_equal(glo.matrices["a1"], glo.matrices["ec"])
    # the assembled aux is exactly the grouped halves (offdiag columns, low then high)
    ds, _ = assemble_two_group(glo, ghi, "ec_offdiag")
    off = [c for c in glo.conn_labels if c.split("->")[0] != c.split("->")[1]]
    np.testing.assert_array_equal(
        ds.aux["half1"], np.vstack([glo.matrices["a1"][off], ghi.matrices["a1"][off]])
    )
    np.testing.assert_array_equal(
        ds.aux["half2"], np.vstack([glo.matrices["a2"][off], ghi.matrices["a2"][off]])
    )
    rel = per_condition_reliability(ds)
    assert rel.shape[0] == 6 and np.isfinite(rel["reliability_icc_c"]).all()
    # and on the within block (singleton S excluded)
    dsw, _ = assemble_two_group(glo, ghi, "ec_within")
    assert list(dsw.feature_meta.index) == ["P->P", "Q->Q"]
    assert np.isfinite(per_condition_reliability(dsw)["reliability_icc_c"]).all()


def test_grouped_bundle_meta_and_passthrough(tmp_path):
    rng = np.random.default_rng(5)
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": rng.standard_normal((3, 4, 4))}, ROIS4)
    p = _group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"])
    g = load_roi_groups(p, ROIS4)
    gb = group_bundle(lo, g)

    assert gb.label == lo.label and gb.source_dir == lo.source_dir
    assert gb.qc is lo.qc and gb.subject_ids == lo.subject_ids
    gself = ["ec_gself", "a1_gself", "a2_gself"]                      # + the D32 self matrices
    assert set(gb.matrices) == set(lo.matrices) | set(gself)
    assert gb.n_connections == 4 and all(m.shape == (3, 4) for m in gb.matrices.values())
    assert gb.meta["roi_names"] == ["X", "Y"]
    assert gb.meta["N_ROIs"] == 2 and gb.meta["N_connections"] == 4
    assert gb.meta["grouping"] == {
        "file": str(p), "K": 2, "group_names": ["X", "Y"],
        "group_sizes": {"X": 2, "Y": 2},
        "roi_to_group": {"A": "X", "B": "X", "C": "Y", "D": "Y"},
        "source_roi_names": ROIS4,
        "n_extra_names": 0,
        "rule": "mean of between-ROI edges; diagonal = within-group mean; singleton diagonal NaN",
        "self_matrices": gself,
        "self_rule": "group mean of member ROIs' self-connections (diagonal only; singleton = its ROI)",
    }
    # the original bundle is untouched
    assert "grouping" not in lo.meta and lo.meta["roi_names"] == ROIS4
    assert lo.matrices["ec"].shape == (3, 16)


def test_double_grouping_refused(tmp_path):
    rng = np.random.default_rng(6)
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": rng.standard_normal((2, 4, 4))}, ROIS4)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", ["X", "X", "Y", "Y"]), ROIS4)
    gb = group_bundle(lo, g)
    g2 = load_roi_groups(_group_file(tmp_path, "g2.csv", ["Z", "Z"]), gb.meta["roi_names"])
    with pytest.raises(GroupingError, match="already grouped"):
        group_bundle(gb, g2)


def test_grouping_mismatch_across_folders_refused(tmp_path):
    rng = np.random.default_rng(7)
    lo = _bundle_from_matrices(tmp_path, "low", {"ec": rng.standard_normal((3, 4, 4))}, ROIS4)
    hi = _bundle_from_matrices(tmp_path, "high", {"ec": rng.standard_normal((3, 4, 4))}, ROIS4)
    g1 = load_roi_groups(_group_file(tmp_path, "g1.csv", ["X", "X", "Y", "Y"]), ROIS4)
    g2 = load_roi_groups(_group_file(tmp_path, "g2.csv", ["X", "Y", "X", "Y"]), ROIS4)
    with pytest.raises(ValueError, match="meta.grouping differs across folders"):
        assemble_two_group(group_bundle(lo, g1), group_bundle(hi, g2), "ec_offdiag")
    with pytest.raises(ValueError, match="meta.grouping differs across folders"):
        assemble_two_group(group_bundle(lo, g1), hi, "ec_offdiag")


# --- blocks ----------------------------------------------------------------------

def _grouped_pair(tmp_path, labels=("X", "X", "Y", "Y"), n_subj=4, seed=8, **qc):
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    out = []
    for folder in ("low", "high"):
        b = _bundle_from_matrices(tmp_path, folder, {"ec": rng.standard_normal((n_subj, 4, 4))}, ROIS4, subs)
        out.append(b)
    g = load_roi_groups(_group_file(tmp_path, "g.csv", list(labels)), ROIS4)
    return out[0], out[1], group_bundle(out[0], g), group_bundle(out[1], g)


def test_block_registry():
    assert WITHIN_BLOCKS == ("ec_within", "fc_within")
    assert BLOCKS["ec_self"].grouped is False
    for b in ("ec_offdiag", "fc", "ec_asym", "ec_sym"):
        assert BLOCKS[b].grouped is None
    for b in WITHIN_BLOCKS:
        spec = BLOCKS[b]
        assert spec.grouped is True and spec.partition == "self"
        assert spec.inclusion == "include_group_offdiag"
    assert (BLOCKS["ec_within"].half1, BLOCKS["ec_within"].half2) == ("a1", "a2")
    assert (BLOCKS["fc_within"].half1, BLOCKS["fc_within"].half2) == ("fc1", "fc2")


def test_ec_self_refused_on_grouped_and_within_refused_on_ungrouped(tmp_path):
    lo, hi, glo, ghi = _grouped_pair(tmp_path)
    with pytest.raises(ValueError, match="self-connections were dropped by grouping"):
        assemble_two_group(glo, ghi, "ec_self")
    for b in WITHIN_BLOCKS:
        with pytest.raises(ValueError, match="requires a grouped bundle"):
            assemble_two_group(lo, hi, b)
    # the between blocks need no special case on a grouped bundle
    for b, p in (("ec_offdiag", 2), ("fc", 2), ("ec_asym", 1), ("ec_sym", 1)):
        ds, _ = assemble_two_group(glo, ghi, b)
        assert ds.n_features == p


def test_within_blocks_exclude_singletons_and_use_offdiag_inclusion(tmp_path):
    lo, hi, glo, ghi = _grouped_pair(tmp_path, labels=("X", "Y", "Y", "Y"))
    # Subject001 usable off-diagonal but not diagonal in HIGH; Subject002 the reverse
    hi_qc = ghi.qc.copy()
    hi_qc.loc["Subject001", "include_group_diag"] = False
    hi_qc.loc["Subject002", "include_group_offdiag"] = False
    ghi = replace(ghi, qc=hi_qc)

    for b, halves in (("ec_within", ("a1", "a2")), ("fc_within", ("fc1", "fc2"))):
        ds, rep = assemble_two_group(glo, ghi, b)
        assert rep.inclusion == "include_group_offdiag"
        assert rep.unusable_1 == ["Subject002"]
        assert list(ds.feature_meta.index) == ["Y->Y"]                  # singleton X dropped
        assert ds.feature_meta["is_diagonal"].all()
        assert ds.feature_meta.loc["Y->Y", "roi_source"] == "Y"
        assert ds.feature_meta.loc["Y->Y", "roi_target"] == "Y"
        assert np.isfinite(ds.X).all() and ds.n_samples == 6
        mat = BLOCKS[b].matrix
        expect = np.concatenate([
            glo.matrices[mat].loc[["Subject000", "Subject001", "Subject003"], "Y->Y"],
            ghi.matrices[mat].loc[["Subject000", "Subject001", "Subject003"], "Y->Y"],
        ])
        np.testing.assert_array_equal(ds.X[:, 0], expect)
        for name, key in zip(("half1", "half2"), halves):
            expect = np.concatenate([
                glo.matrices[key].loc[["Subject000", "Subject001", "Subject003"], "Y->Y"],
                ghi.matrices[key].loc[["Subject000", "Subject001", "Subject003"], "Y->Y"],
            ])
            np.testing.assert_array_equal(ds.aux[name][:, 0], expect)


def test_within_block_all_singletons_refused(tmp_path):
    _, _, glo, ghi = _grouped_pair(tmp_path, labels=("P", "Q", "R", "S"))
    with pytest.raises(ValueError, match="every group is a singleton"):
        assemble_two_group(glo, ghi, "ec_within")


def test_nbs_refuses_within_blocks(tmp_path):
    _, _, glo, ghi = _grouped_pair(tmp_path)
    for b in WITHIN_BLOCKS:
        with pytest.raises(NbsError, match="within-group block"):
            run_nbs(glo, ghi, LABEL, settings=NbsSettings(n_permutations=5, blocks=(b,)),
                    results_root=tmp_path / "results")
    assert not (tmp_path / "results").exists()


# --- end to end on an 8-ROI / 3-group fixture --------------------------------------

ROIS8 = [f"R{k}" for k in range(8)]
LABELS8 = ["G1", "G1", "G1", "G2", "G2", "G2", "G2", "G3"]       # G3 = singleton
PLANTED = [f"{s}->{t}" for s in ("R0", "R1", "R2") for t in ("R3", "R4", "R5", "R6")]   # the G1->G2 group edge
P_EXPECT = {"ec_offdiag": 6, "ec_asym": 3, "ec_sym": 3, "fc": 6, "ec_within": 2, "fc_within": 2}


def _grouped_graph_bundles(tmp_path, *, n_subj=16, effect=1.0, seed=0):
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    conn = conn_labels(ROIS8)
    n_conn = len(conn)
    low_base = rng.standard_normal((n_subj, n_conn))
    high_base = low_base + rng.standard_normal((n_subj, n_conn)) * 0.3
    for e in PLANTED:
        high_base[:, conn.index(e)] += effect

    def _mats(base):
        return {
            "ec": base,
            "a1": base + rng.standard_normal((n_subj, n_conn)) * 0.2,
            "a2": base + rng.standard_normal((n_subj, n_conn)) * 0.2,
            "fc": rng.standard_normal((n_subj, n_conn)),
            "fc1": rng.standard_normal((n_subj, n_conn)),
            "fc2": rng.standard_normal((n_subj, n_conn)),
        }

    _write_bundle(tmp_path / "low" / "export", subs, _mats(low_base), rois=ROIS8)
    _write_bundle(tmp_path / "high" / "export", subs, _mats(high_base), rois=ROIS8)
    lo, hi = load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)
    g = load_roi_groups(_group_file(tmp_path, "groups.csv", LABELS8), ROIS8)
    return group_bundle(lo, g), group_bundle(hi, g)


def _assert_grouping_echo(m: dict) -> None:
    for folder in ("0", "1"):
        grp = m["source_bundles"][folder]["grouping"]
        assert grp["K"] == 3 and grp["group_names"] == ["G1", "G2", "G3"]
        assert grp["group_sizes"] == {"G1": 3, "G2": 4, "G3": 1}
        assert m["source_bundles"][folder]["roi_names"] == ["G1", "G2", "G3"]
        assert m["source_bundles"][folder]["N_ROIs"] == 3


def test_mass_univariate_on_grouped_bundles(tmp_path):
    glo, ghi = _grouped_graph_bundles(tmp_path, seed=1)
    blocks = tuple(P_EXPECT)
    res = run_mass_univariate(
        glo, ghi, LABEL, settings=MassUnivSettings(blocks=blocks, n_permutations=200, seed=0),
        results_root=tmp_path / "results", run_id="mu_grouped",
    )
    m = res.manifest
    assert m["blocks"] == list(blocks) and m["design"] == "paired"
    _assert_grouping_echo(m)
    for b, p in P_EXPECT.items():
        f = res.blocks[b].features
        assert len(f) == p and m["per_block"][b]["n_features"] == p, b
        assert np.isfinite(f["t"]).all()
    ec = res.blocks["ec_offdiag"].features
    assert ec["t"].abs().idxmax() == "G1->G2"
    assert ec.loc["G1->G2", "p_perm_fwer"] < 0.05
    asym = res.blocks["ec_asym"].features
    assert asym["t"].abs().idxmax() == "G1<>G2" and asym.loc["G1<>G2", "t"] > 0
    assert list(res.blocks["ec_within"].features.index) == ["G1->G1", "G2->G2"]
    assert res.blocks["ec_within"].features["is_diagonal"].all()
    assert np.isfinite(res.blocks["ec_within"].features["reliability_icc_c"]).all()


def test_classification_on_grouped_bundles(tmp_path):
    glo, ghi = _grouped_graph_bundles(tmp_path, seed=2)
    blocks = tuple(P_EXPECT)
    res = run_classification(
        glo, ghi, LABEL,
        settings=ClassificationSettings(blocks=blocks, top_k=3, n_permutations=4, seed=0),
        results_root=tmp_path / "results", run_id="clf_grouped",
    )
    m = res.manifest
    _assert_grouping_echo(m)
    for b, p in P_EXPECT.items():
        blk = res.blocks[b]
        assert len(blk.features) == p and m["per_block"][b]["n_features"] == p, b
        assert (blk.cv_folds["n_selected"] == min(3, p)).all()
    assert m["pooled_metrics"]["ec_offdiag"]["bac"] > 0.8


def test_nbs_on_grouped_bundles(tmp_path):
    glo, ghi = _grouped_graph_bundles(tmp_path, seed=3)
    res = run_nbs(
        glo, ghi, LABEL, settings=NbsSettings(blocks=("ec_offdiag", "ec_asym", "fc"), n_permutations=30, seed=0),
        results_root=tmp_path / "results", run_id="nbs_grouped",
    )
    m = res.manifest
    _assert_grouping_echo(m)
    for b in ("ec_offdiag", "ec_asym", "fc"):
        pb = m["per_block"][b]
        assert pb["n_features"] == P_EXPECT[b] and pb["n_nodes"] == 3
    ec = res.blocks["ec_offdiag"]
    assert len(ec.edges) == 6
    assert ec.edges["t"].abs().idxmax() == "G1->G2"
    assert m["per_block"]["ec_offdiag"]["n_suprathreshold"] >= 1
    assert set(ec.edges.index[ec.edges["component_id"] == 0]) >= {"G1->G2"}


def test_tuning_on_grouped_bundles(tmp_path):
    glo, ghi = _grouped_graph_bundles(tmp_path, n_subj=12, seed=4)
    res = run_classification_tuning(
        glo, ghi, LABEL,
        settings=TuningSettings(blocks=("ec_offdiag", "ec_within"), top_k_grid=(2, None),
                                C_grid=(0.1, 1.0), n_splits_inner=3),
        results_root=tmp_path / "results", run_id="tune_grouped",
    )
    m = res.manifest
    _assert_grouping_echo(m)
    assert m["per_block"]["ec_offdiag"]["n_features"] == 6
    assert m["per_block"]["ec_within"]["n_features"] == 2
    # the grid is clipped to P: top_k None → 6 on ec_offdiag, and (2, None) collapse to 2 on ec_within
    assert sorted(res.blocks["ec_offdiag"].sweep["top_k"].unique()) == [2, 6]
    assert sorted(res.blocks["ec_within"].sweep["top_k"].unique()) == [2]


# --- grouping + covariates together (D13 × D6) ---------------------------

def _grouped_covariate_table(bundle_low, seed=0):
    """Long-format subject table (one row per subject × condition, §1.8) with two
    random, non-condition-linked physiology-like columns — the per-session case
    of a two-condition study, with values that leave the planted effect intact."""
    rng = np.random.default_rng(seed)
    subs = list(bundle_low.subject_ids)
    return pd.DataFrame({
        "subject_id": subs * 2,
        "condition": ["0"] * len(subs) + ["1"] * len(subs),
        "hr": rng.uniform(55, 80, size=2 * len(subs)).round(0),
        "sys_bp": rng.uniform(105, 135, size=2 * len(subs)).round(0),
    })


def test_grouped_bundles_with_covariates(tmp_path):
    glo, ghi = _grouped_graph_bundles(tmp_path, seed=1)
    blocks = tuple(P_EXPECT)
    covs = ("hr", "sys_bp")
    table = _grouped_covariate_table(glo)
    kw = dict(results_root=tmp_path / "results")

    # mass-univariate: raw vs adjusted on the same grouped bundles
    raw = run_mass_univariate(
        glo, ghi, LABEL, settings=MassUnivSettings(blocks=blocks, n_permutations=50, seed=0),
        run_id="mu_grouped_raw", **kw,
    )
    adj = run_mass_univariate(
        glo, ghi, LABEL,
        settings=MassUnivSettings(blocks=blocks, n_permutations=50, seed=0, covariates=covs),
        run_id="mu_grouped_adj", covariates_table=table, **kw,
    )
    m = adj.manifest
    _assert_grouping_echo(m)                                    # grouping echo survives adjustment
    assert m["covariates"] == list(covs)
    assert m["confound_adjustment"] == "ols_residualization_pre_test"
    assert raw.manifest["covariates"] == [] and raw.manifest["confound_adjustment"] is None
    for b, p in P_EXPECT.items():
        fr, fa = raw.blocks[b].features, adj.blocks[b].features
        assert len(fa) == p and m["per_block"][b]["n_features"] == p, b
        assert list(fa.index) == list(fr.index)
        assert np.isfinite(fa["t"]).all()
        # the split halves are never residualised: reliability is identical to the raw run
        pd.testing.assert_series_equal(fa["reliability_icc_c"], fr["reliability_icc_c"])
        pd.testing.assert_series_equal(fa["disattenuation_ceiling"], fr["disattenuation_ceiling"])
        # ... while the adjusted contrast is a different one (X was residualised)
        assert not np.allclose(fa["t"], fr["t"])
    # a non-condition-linked covariate leaves the planted G1->G2 effect detectable
    assert adj.blocks["ec_offdiag"].features["t"].abs().idxmax() == "G1->G2"
    assert adj.blocks["ec_offdiag"].features.loc["G1->G2", "p_unc"] < 1e-3

    # classification: in-fold residualisation on the grouped bundles
    clf = run_classification(
        glo, ghi, LABEL,
        settings=ClassificationSettings(blocks=blocks, top_k=3, n_permutations=4, seed=0, covariates=covs),
        run_id="clf_grouped_adj", covariates_table=table, **kw,
    )
    mc = clf.manifest
    _assert_grouping_echo(mc)
    assert mc["covariates"] == list(covs)
    assert mc["confound_adjustment"] == "ols_residualization_in_fold"
    for b, p in P_EXPECT.items():
        blk = clf.blocks[b]
        assert len(blk.features) == p and mc["per_block"][b]["n_features"] == p, b
        assert (blk.cv_folds["n_selected"] == min(3, p)).all()
        assert len(blk.permnull) == 4
    assert mc["pooled_metrics"]["ec_offdiag"]["bac"] > 0.8
