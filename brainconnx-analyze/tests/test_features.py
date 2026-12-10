"""Tests for feature-block assembly (interface ②, adapter side), synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import (
    BLOCKS,
    AssemblyWarning,
    PAIR_BLOCKS,
    assemble_all_blocks,
    assemble_two_group,
    load_roi_set,
    pair_transform,
    partition_columns,
    roi_pairs,
)

LABEL = "toy"
CONN = ["R1->R1", "R1->R2", "R2->R1", "R2->R2"]  # self: R1->R1,R2->R2 | off: R1->R2,R2->R1
ALL_MATRICES = ("ec", "fc", "fc1", "fc2", "a1", "a2")


def _write_bundle(export: Path, subs, *, usable_offdiag=None, usable_diag=None):
    """Write a bundle with the given subjects; usable_* default to all-True."""
    export.mkdir(parents=True, exist_ok=True)
    n = len(subs)
    usable_offdiag = [True] * n if usable_offdiag is None else usable_offdiag
    usable_diag = [True] * n if usable_diag is None else usable_diag
    rng = np.random.default_rng(abs(hash(export.parent.name)) % (2**32))

    for key in ALL_MATRICES:
        vals = rng.standard_normal((n, len(CONN)))
        df = pd.DataFrame(vals, columns=CONN)
        df.insert(0, "subject_id", subs)
        df.to_parquet(export / f"{key}_{LABEL}.parquet", index=False)

    # Labels sidecar: the loader assigns connection labels by position from it.
    pd.DataFrame({
        "index": range(1, len(CONN) + 1), "label": CONN,
        "source_roi": [c.split("->")[0] for c in CONN],
        "target_roi": [c.split("->")[1] for c in CONN],
    }).to_csv(export / f"ec_{LABEL}_labels.csv", index=False)

    qc = pd.DataFrame({
        "subject_id": subs,
        "subject_id_raw": subs,
        "sh_available": [True] * n,
        "include_group_offdiag": usable_offdiag,
        "include_group_diag": usable_diag,
    })
    qc.to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)

    meta = {"format_version": "1", "roi_set_label": LABEL, "N_ROIs": 2,
            "N_connections": 4, "roi_names": ["R1", "R2"],
            "available_matrices": list(ALL_MATRICES)}
    (export / f"{LABEL}_meta.json").write_text(json.dumps(meta))


def _pair(tmp_path, low_subs, high_subs, **low_kw_high_kw):
    low = tmp_path / "low"
    high = tmp_path / "high"
    _write_bundle(low / "export", low_subs, **low_kw_high_kw.get("low", {}))
    _write_bundle(high / "export", high_subs, **low_kw_high_kw.get("high", {}))
    return load_roi_set(low, LABEL), load_roi_set(high, LABEL)


def test_partition_columns():
    part = partition_columns(CONN)
    assert part["self"] == ["R1->R1", "R2->R2"]
    assert part["offdiag"] == ["R1->R2", "R2->R1"]


def test_paired_offdiag_shapes_and_groups(tmp_path):
    subs = ["Subject001", "Subject002", "Subject003"]
    lo, hi = _pair(tmp_path, subs, subs)
    ds, rep = assemble_two_group(lo, hi, "ec_offdiag")

    assert rep.design == "paired"
    assert ds.n_samples == 6 and ds.n_features == 2      # 3 paired subjects × 2 conditions, 2 offdiag conns
    assert list(ds.y) == [0, 0, 0, 1, 1, 1]
    # each subject appears twice in groups (holds out together under GroupKFold)
    assert sorted(ds.groups.tolist()) == sorted(subs * 2)
    # aux present and aligned
    assert set(ds.aux) == {"half1", "half2"}
    assert ds.aux["half1"].shape == ds.X.shape
    # off-diagonal feature_meta
    assert list(ds.feature_meta.index) == ["R1->R2", "R2->R1"]
    assert not ds.feature_meta["is_diagonal"].any()


def test_self_block_uses_diagonal(tmp_path):
    subs = ["Subject001", "Subject002"]
    lo, hi = _pair(tmp_path, subs, subs)
    ds, _ = assemble_two_group(lo, hi, "ec_self")
    assert list(ds.feature_meta.index) == ["R1->R1", "R2->R2"]
    assert ds.feature_meta["is_diagonal"].all()


def test_fc_block_uses_fc_halves(tmp_path):
    subs = ["Subject001", "Subject002"]
    lo, hi = _pair(tmp_path, subs, subs)
    ds, _ = assemble_two_group(lo, hi, "fc")
    # fc block: off-diagonal, aux drawn from fc1/fc2 (not a1/a2)
    assert ds.n_features == 2
    assert set(ds.aux) == {"half1", "half2"}


def test_inclusion_intersection_drops_unusable(tmp_path):
    subs = ["Subject001", "Subject002", "Subject003"]
    # Subject003 unusable off-diagonal in HIGH only
    lo, hi = _pair(
        tmp_path, subs, subs,
        high={"usable_offdiag": [True, True, False]},
    )
    ds, rep = assemble_two_group(lo, hi, "ec_offdiag")
    assert rep.n_included_subjects == 2
    assert ds.n_samples == 4
    assert rep.unusable_1 == ["Subject003"]
    assert rep.unusable_0 == []


@pytest.mark.parametrize("flags", [
    [1, 1, 0],                       # 0/1 as pipeline 1 writes it
    [True, True, False],             # bool
    [1.0, 1.0, 0.0],                 # 0/1 read back as float
    ["true", "TRUE", "false"],       # spelled out
])
def test_valid_inclusion_columns_behave_as_before(tmp_path, flags):
    subs = ["Subject001", "Subject002", "Subject003"]
    lo, hi = _pair(tmp_path, subs, subs, high={"usable_offdiag": flags})
    ds, rep = assemble_two_group(lo, hi, "ec_offdiag")
    assert rep.n_included_subjects == 2 and rep.unusable_1 == ["Subject003"]


@pytest.mark.parametrize("flags, n_bad", [
    ([1, None, 1], 1),               # a blank cell must not be read as "included"
    ([1, "yes", "2"], 2),            # neither 0/1 nor true/false
    ([None, None, 0], 2),
])
def test_blank_or_bad_inclusion_cell_raises(tmp_path, flags, n_bad):
    subs = ["Subject001", "Subject002", "Subject003"]
    lo, hi = _pair(tmp_path, subs, subs, high={"usable_offdiag": flags})
    with pytest.raises(ValueError, match=rf"'include_group_offdiag' has {n_bad} cell\(s\) that are blank"):
        assemble_two_group(lo, hi, "ec_offdiag")


def test_differential_presence_reported(tmp_path):
    lo, hi = _pair(
        tmp_path,
        ["Subject001", "Subject002", "Subject003"],
        ["Subject001", "Subject002"],  # Subject003 missing from the second folder
    )
    with pytest.warns(AssemblyWarning, match=r"1 subject\(s\) only in folder '0'"):   # R99
        ds, rep = assemble_two_group(lo, hi, "ec_offdiag")
    assert rep.design == "paired"
    assert rep.only_in_0 == ["Subject003"]
    assert ds.n_samples == 4  # 2 shared × 2 conditions


def test_unpaired_when_disjoint(tmp_path):
    lo, hi = _pair(
        tmp_path,
        ["Patient01", "Patient02"],
        ["Control01", "Control02", "Control03"],
    )
    ds, rep = assemble_two_group(lo, hi, "ec_offdiag")
    assert rep.design == "unpaired"
    assert ds.n_samples == 5              # 2 + 3, each subject once
    assert list(ds.y) == [0, 0, 1, 1, 1]
    assert len(set(ds.groups.tolist())) == 5


def test_assemble_all_blocks(tmp_path):
    subs = ["Subject001", "Subject002"]
    lo, hi = _pair(tmp_path, subs, subs)
    out = assemble_all_blocks(lo, hi)
    assert set(out) == {"ec_self", "ec_offdiag", "fc"}
    # self block N_features = N_ROIs = 2; offdiag = N^2 - N = 2
    assert out["ec_self"][0].n_features == 2
    assert out["ec_offdiag"][0].n_features == 2


def test_conn_label_mismatch_raises(tmp_path):
    subs = ["Subject001", "Subject002"]
    lo, hi = _pair(tmp_path, subs, subs)
    # tamper: give high a different label set
    object.__setattr__(hi, "conn_labels", ["X->X", "X->Y", "Y->X", "Y->Y"])
    with pytest.raises(ValueError, match="conn_labels differ"):
        assemble_two_group(lo, hi, "ec_offdiag")


# --- D15 pair blocks --------------------------------------------------------

def _directed_frame(rois, fill):
    """subjects × 'src->tgt' frame for 1 subject; ``fill(src, tgt)`` gives each value."""
    cols = [f"{s}->{t}" for s in rois for t in rois]
    return pd.DataFrame([[fill(*c.split("->")) for c in cols]], columns=cols, index=["S0"])


def test_pair_transform_identities():
    rois = ["A", "B", "C"]
    idx = {r: i for i, r in enumerate(rois)}
    sym = _directed_frame(rois, lambda s, t: 1.0 + idx[s] + idx[t])          # M[s,t] == M[t,s]
    anti = _directed_frame(rois, lambda s, t: float(idx[s] - idx[t]))        # M[s,t] == -M[t,s]
    gen = _directed_frame(rois, lambda s, t: 10.0 * idx[s] + idx[t] + 0.5)   # generic

    # column count N(N-1)/2 and order: a outer, b inner, a before b in roi_names
    assert list(pair_transform(gen, rois, "asym").columns) == ["A<>B", "A<>C", "B<>C"]
    assert roi_pairs(rois) == [("A", "B"), ("A", "C"), ("B", "C")]
    assert not any("->" in c for c in pair_transform(gen, rois, "sym").columns)

    # symmetric input → zero asym; antisymmetric input → zero sym
    assert (pair_transform(sym, rois, "asym").to_numpy() == 0).all()
    assert (pair_transform(anti, rois, "sym").to_numpy() == 0).all()

    # sym ± asym/2 recovers the two directed values
    a = pair_transform(gen, rois, "asym").to_numpy()
    m = pair_transform(gen, rois, "sym").to_numpy()
    ab = gen[["A->B", "A->C", "B->C"]].to_numpy()
    ba = gen[["B->A", "C->A", "C->B"]].to_numpy()
    np.testing.assert_allclose(m + a / 2, ab)
    np.testing.assert_allclose(m - a / 2, ba)

    # sign convention on a named example: A before B, A->B stronger ⇒ positive
    ex = _directed_frame(rois, lambda s, t: 2.0 if (s, t) == ("A", "B") else 0.5)
    assert pair_transform(ex, rois, "asym").loc["S0", "A<>B"] == pytest.approx(1.5)
    assert pair_transform(ex, rois, "sym").loc["S0", "A<>B"] == pytest.approx(1.25)
    # ... and the orientation follows roi_names order, not the alphabet
    flipped = pair_transform(ex, ["B", "A", "C"], "asym")
    assert list(flipped.columns) == ["B<>A", "B<>C", "A<>C"]
    assert flipped.loc["S0", "B<>A"] == pytest.approx(-1.5)

    # NaN propagates; bad kind / missing column raise
    nan = gen.copy()
    nan.loc["S0", "B->A"] = np.nan
    out = pair_transform(nan, rois, "asym")
    assert np.isnan(out.loc["S0", "A<>B"]) and np.isfinite(out.loc["S0", "A<>C"])
    with pytest.raises(ValueError, match="kind"):
        pair_transform(gen, rois, "diff")
    with pytest.raises(ValueError, match="absent"):
        pair_transform(gen.drop(columns=["C->A"]), rois, "sym")


def test_pair_blocks_specs_and_registry():
    assert PAIR_BLOCKS == ("ec_asym", "ec_sym")
    for name in PAIR_BLOCKS:
        spec = BLOCKS[name]
        assert spec.matrix == "ec" and spec.partition == "offdiag"
        assert spec.inclusion == "include_group_offdiag"
        assert (spec.half1, spec.half2) == ("a1", "a2")
    assert BLOCKS["ec_asym"].combine == "asym" and BLOCKS["ec_sym"].combine == "sym"
    # the three original specs carry no transform
    assert all(BLOCKS[b].combine is None for b in ("ec_self", "ec_offdiag", "fc"))


@pytest.mark.parametrize("block,kind", [("ec_asym", "asym"), ("ec_sym", "sym")])
def test_pair_block_assembly_two_roi(tmp_path, block, kind):
    subs = ["Subject001", "Subject002", "Subject003"]
    lo, hi = _pair(tmp_path, subs, subs)
    ds, rep = assemble_two_group(lo, hi, block)

    assert rep.design == "paired" and rep.block == block
    assert ds.n_samples == 6 and ds.n_features == 1           # one pair for 2 ROIs
    assert list(ds.feature_meta.index) == ["R1<>R2"]
    assert ds.feature_meta.index.name == "feature_id"
    assert list(ds.feature_meta.columns) == ["roi_source", "roi_target", "is_diagonal"]
    assert ds.feature_meta.loc["R1<>R2", "roi_source"] == "R1"
    assert ds.feature_meta.loc["R1<>R2", "roi_target"] == "R2"
    assert not ds.feature_meta["is_diagonal"].any()

    # X is the transform of the EC off-diagonal, rows low then high
    expect_X = np.vstack([
        pair_transform(lo.matrices["ec"], ["R1", "R2"], kind).loc[subs].to_numpy(),
        pair_transform(hi.matrices["ec"], ["R1", "R2"], kind).loc[subs].to_numpy(),
    ])
    np.testing.assert_array_equal(ds.X, expect_X)

    # derived halves present and equal to the same transform of a1 / a2
    assert set(ds.aux) == {"half1", "half2"}
    for name, key in (("half1", "a1"), ("half2", "a2")):
        expect = np.vstack([
            pair_transform(lo.matrices[key], ["R1", "R2"], kind).loc[subs].to_numpy(),
            pair_transform(hi.matrices[key], ["R1", "R2"], kind).loc[subs].to_numpy(),
        ])
        np.testing.assert_array_equal(ds.aux[name], expect)


def test_pair_blocks_share_offdiag_inclusion(tmp_path):
    subs = ["Subject001", "Subject002", "Subject003"]
    lo, hi = _pair(tmp_path, subs, subs, high={"usable_offdiag": [True, True, False]})
    off, rep_off = assemble_two_group(lo, hi, "ec_offdiag")
    asym, rep_asym = assemble_two_group(lo, hi, "ec_asym")
    assert rep_asym.n_included_subjects == rep_off.n_included_subjects == 2
    assert rep_asym.unusable_1 == ["Subject003"]
    assert asym.groups.tolist() == off.groups.tolist()


def test_assemble_all_blocks_accepts_all_five_ungrouped(tmp_path):
    subs = ["Subject001", "Subject002"]
    lo, hi = _pair(tmp_path, subs, subs)
    # the D13 within blocks and D32's ec_self_group need a grouped bundle
    # (test_grouping.py / test_components.py); the other five are the ungrouped set
    ungrouped = tuple(b for b in BLOCKS if BLOCKS[b].grouped is not True)
    assert ungrouped == ("ec_self", "ec_offdiag", "fc", "ec_asym", "ec_sym")
    out = assemble_all_blocks(lo, hi, ungrouped)
    assert set(out) == {"ec_self", "ec_offdiag", "fc", "ec_asym", "ec_sym"}
    assert out["ec_asym"][0].n_features == 1 and out["ec_sym"][0].n_features == 1
