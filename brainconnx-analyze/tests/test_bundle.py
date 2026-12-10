"""Tests for the bundle reader (interface ①), against synthetic fixtures.

Self-contained: each test writes a tiny Parquet/CSV/JSON bundle to a tmp dir, so
nothing depends on a live dataset.

Fixtures mirror what pipeline 1 writes: Parquet connection columns are the
positional short names ``c1..cN`` and ``<label>_meta.json`` carries ``roi_names``.
The loader rebuilds the full connection labels from ``roi_names`` (column-major
``A(:)``) and assigns them by position — the labels CSV is a human sidecar and is
not read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity.bundle import (
    BundleError,
    RoiSetBundle,
    discover_roi_sets,
    load_folder,
    load_roi_set,
)
from bcx_analyze.connectivity.features import partition_columns

LABEL = "toy"
ROIS = ["R1", "R2"]
CONN_LABELS = ["R1->R1", "R1->R2", "R2->R1", "R2->R2"]  # 2 ROIs, column-major
SUBS = ["Subject001", "Subject002", "Subject003"]
ALL_MATRICES = ("ec", "fc", "fc1", "fc2", "a1", "a2")


def _labels_from_rois(rois: list[str]) -> list[str]:
    """Column-major A(:): outer loop source j, inner loop target i."""
    return [f"{src}->{tgt}" for src in rois for tgt in rois]


def _write_labels_csv(path: Path, labels: list[str]) -> None:
    """Human-facing sidecar (pandas quotes commas). No longer read by the loader."""
    pd.DataFrame({
        "index": range(1, len(labels) + 1), "label": labels,
        "source_roi": [lbl.split("->")[0] for lbl in labels],
        "target_roi": [lbl.split("->")[1] for lbl in labels],
    }).to_csv(path, index=False)


def _write_bundle(
    export: Path,
    *,
    rois: list[str] = ROIS,
    matrices=ALL_MATRICES,
    break_order: str | None = None,
    extra_column: str | None = None,
    label_named_columns: bool = False,
    declared=None,
    n_conn: int | None = None,
    omit_roi_names: bool = False,
) -> None:
    """Write a minimal valid bundle; kwargs inject specific defects."""
    export.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    labels = _labels_from_rois(rois)
    n = len(labels)

    for key in matrices:
        vals = rng.standard_normal((len(SUBS), n))
        if key in ("a1", "a2"):
            vals[2, :] = np.nan  # Subject003 has no split-half
        # Pipeline 1 writes positional names; older bundles wrote the labels.
        cols = list(labels) if label_named_columns else [f"c{k}" for k in range(1, n + 1)]
        df = pd.DataFrame(vals, columns=cols)
        if extra_column == key:
            df[f"c{n + 1}"] = 0.0  # one connection column too many
        ids = SUBS.copy()
        if break_order == key:
            ids = [SUBS[1], SUBS[0], SUBS[2]]  # permuted subject order
        df.insert(0, "subject_id", ids)
        df.to_parquet(export / f"{key}_{LABEL}.parquet", index=False)

    _write_labels_csv(export / f"ec_{LABEL}_labels.csv", labels)  # sidecar, not read

    qc = pd.DataFrame(
        {
            "subject_id": SUBS,
            "subject_id_raw": [s + "_high" for s in SUBS],
            "sh_available": [True, True, False],
            "cc_offdiag": [0.30, 0.40, 0.10],
            "include_group_offdiag": [True, True, False],
        }
    )
    qc.to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)

    meta = {
        "format_version": "1",
        "roi_set_label": LABEL,
        "N_ROIs": len(rois),
        "N_connections": n if n_conn is None else n_conn,
        "available_matrices": list(declared) if declared is not None else list(matrices),
        "label_file": f"ec_{LABEL}_labels.csv",
    }
    if not omit_roi_names:
        meta["roi_names"] = list(rois)
    (export / f"{LABEL}_meta.json").write_text(json.dumps(meta))


def test_discover_from_output_dir_and_export_dir(tmp_path):
    _write_bundle(tmp_path / "export")
    assert discover_roi_sets(tmp_path) == [LABEL]           # output dir
    assert discover_roi_sets(tmp_path / "export") == [LABEL]  # export dir directly


def test_load_shapes_labels_and_alignment(tmp_path):
    _write_bundle(tmp_path / "export")
    b = load_roi_set(tmp_path, LABEL)

    assert isinstance(b, RoiSetBundle)
    assert b.n_subjects == 3
    assert b.n_connections == 4
    assert b.conn_labels == CONN_LABELS
    assert set(b.matrices) == set(ALL_MATRICES)
    assert b.subject_ids == SUBS
    assert b.qc.index.name == "subject_id"


def test_positional_columns_are_renamed_to_labels(tmp_path):
    """Parquet stores c1..cN; every loaded matrix carries the full labels."""
    _write_bundle(tmp_path / "export")
    raw = pd.read_parquet(tmp_path / "export" / f"ec_{LABEL}.parquet")
    assert list(raw.columns) == ["subject_id", "c1", "c2", "c3", "c4"]

    b = load_roi_set(tmp_path, LABEL)
    for key, df in b.matrices.items():
        assert list(df.columns) == CONN_LABELS, key
    # values travel with their position: column k <-> connection k
    np.testing.assert_array_equal(
        b.matrices["ec"]["R2->R1"].to_numpy(), raw["c3"].to_numpy()
    )


def test_long_labels_round_trip(tmp_path):
    """Labels far beyond MATLAB's 63-char variable-name cap (rebuilt from roi_names)."""
    rois = [
        "FP r (Frontal Pole Right)",
        "IFG tri r (Inferior Frontal Gyrus pars triangularis Right)",
        "PCC (Posterior Cingulate Cortex bilateral midline)",
    ]
    labels = _labels_from_rois(rois)
    assert max(len(lbl) for lbl in labels) > 63
    _write_bundle(tmp_path / "export", rois=rois)

    b = load_roi_set(tmp_path, LABEL)
    assert b.conn_labels == labels
    assert b.n_connections == 9
    assert list(b.matrices["fc"].columns) == labels
    parts = partition_columns(b.conn_labels)
    assert parts["self"] == [f"{r}->{r}" for r in rois]
    assert len(parts["offdiag"]) == 6
    assert b.matrices["ec"][labels[1]].notna().all()


def test_comma_in_roi_name_round_trips(tmp_path):
    """Atlas ROI names that contain commas.

    Labels come from meta.roi_names (JSON-encoded, comma-safe), so the unquoted
    labels CSV that broke the old loader is irrelevant — loading and '->'
    partitioning still work.
    """
    rois = [
        "sLOC r (Lateral Occipital Cortex, superior division Right)",
        "iLOC l (Lateral Occipital Cortex, inferior division Left)",
    ]
    labels = _labels_from_rois(rois)
    _write_bundle(tmp_path / "export", rois=rois)

    b = load_roi_set(tmp_path, LABEL)
    assert b.conn_labels == labels
    assert b.n_connections == 4
    assert list(b.matrices["ec"].columns) == labels
    parts = partition_columns(b.conn_labels)
    assert parts["self"] == [f"{r}->{r}" for r in rois]
    assert len(parts["offdiag"]) == 2


def test_legacy_label_named_columns_load_identically(tmp_path):
    """Older bundles named columns by label; names are ignored, position rules."""
    _write_bundle(tmp_path / "export", label_named_columns=True)
    b = load_roi_set(tmp_path, LABEL)
    assert b.conn_labels == CONN_LABELS
    assert list(b.matrices["a2"].columns) == CONN_LABELS


def test_unavailable_subject_is_nan_and_flagged(tmp_path):
    _write_bundle(tmp_path / "export")
    b = load_roi_set(tmp_path, LABEL)
    assert b.matrices["a1"].loc["Subject003"].isna().all()
    assert not bool(b.qc.loc["Subject003", "sh_available"])
    # available subjects are not NaN
    assert not b.matrices["a1"].loc["Subject001"].isna().any()


def test_optional_matrix_absent_is_fine(tmp_path):
    # a run without split-half: only ec + fc present, and meta declares only those
    _write_bundle(tmp_path / "export", matrices=("ec", "fc"))
    b = load_roi_set(tmp_path, LABEL)
    assert set(b.matrices) == {"ec", "fc"}


def test_load_folder(tmp_path):
    _write_bundle(tmp_path / "export")
    d = load_folder(tmp_path)
    assert list(d) == [LABEL]
    assert d[LABEL].label == LABEL


def test_missing_ec_raises(tmp_path):
    _write_bundle(tmp_path / "export", matrices=("fc",), declared=("fc",))
    with pytest.raises(BundleError, match="without EC"):
        load_roi_set(tmp_path, LABEL)


def test_missing_meta_raises(tmp_path):
    _write_bundle(tmp_path / "export")
    (tmp_path / "export" / f"{LABEL}_meta.json").unlink()
    with pytest.raises(BundleError, match="missing meta"):
        load_roi_set(tmp_path, LABEL)


def test_missing_roi_names_in_meta_raises(tmp_path):
    _write_bundle(tmp_path / "export", omit_roi_names=True)
    with pytest.raises(BundleError, match="roi_names"):
        load_roi_set(tmp_path, LABEL)


def test_row_misalignment_raises(tmp_path):
    _write_bundle(tmp_path / "export", break_order="fc")
    with pytest.raises(BundleError, match="subject_id order"):
        load_roi_set(tmp_path, LABEL)


def test_connection_column_count_mismatch_raises(tmp_path):
    _write_bundle(tmp_path / "export", extra_column="a1")
    with pytest.raises(BundleError, match=r"a1_toy.parquet: 5 connection columns"):
        load_roi_set(tmp_path, LABEL)


def test_meta_declares_absent_matrix_raises(tmp_path):
    _write_bundle(
        tmp_path / "export",
        matrices=("ec",),
        declared=("ec", "fc", "fc1", "fc2", "a1", "a2"),
    )
    with pytest.raises(BundleError, match="declares"):
        load_roi_set(tmp_path, LABEL)


def test_n_connections_mismatch_raises(tmp_path):
    _write_bundle(tmp_path / "export", n_conn=99)
    with pytest.raises(BundleError, match="N_connections"):
        load_roi_set(tmp_path, LABEL)
