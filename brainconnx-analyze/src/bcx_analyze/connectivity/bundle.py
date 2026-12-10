"""Bundle reader — the pipeline-1 → pipeline-2 on-disk contract (interface ①).

Reads one pipeline-1 output folder's ``export/`` bundle for a given ROI set: the
Parquet feature matrices, ``qc_metrics_``, the labels sidecar, and the
consolidated ``<label>_meta.json``. See ``docs/bundle_format.md`` for the
contract.

This is the "read one folder's bundle" layer only. Multi-folder design detection
(folders → groups, feature blocks → ``AnalysisDataset``) is a separate module.

Row alignment is the bundle's core invariant: every matrix and ``qc_metrics_``
shares one subject order. Rows for unavailable subjects are all-NaN (never
dropped); ``qc.sh_available`` flags split-half availability. ``subject_id`` is
the join key, so it must be unique (interface ① §1.3): a repeated id is a
:class:`BundleError`. It is read as text with NA parsing off, so an id such as
``NA`` stays ``"NA"``.

Column identity comes from ``<label>_meta.json``'s ``roi_names``, not from the
Parquet column names. Pipeline 1 stores the connection columns under short
positional names (``c1..cN``; MATLAB caps table variable names at 63 chars, which
descriptive ROI names exceed). The loader rebuilds the connection labels from
``roi_names`` in the fixed column-major ``A(:)`` order (source *j* outer, target
*i* inner — matching ``bcx_connection_labels``), checks every matrix has exactly
N² connection columns after ``subject_id``, and assigns the labels by position;
stored column names are never consulted, so older bundles whose columns were
label-named load identically. ``roi_names`` is JSON-encoded, hence safe for ROI
names containing commas/quotes (e.g. Harvard-Oxford atlas names) — unlike the
hand-rolled ``ec_<label>_labels.csv`` sidecar, which pipeline 1 writes unquoted;
that file is now human-facing only and is not read here. Loading raises
:class:`BundleError` on any mismatch — failing loud is deliberate.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# The six wide numeric matrices, by file-prefix / logical key. 'ec' is required;
# the rest are optional (a run without split-half omits a1/a2, etc.).
MATRIX_KEYS: tuple[str, ...] = ("ec", "fc", "fc1", "fc2", "a1", "a2")

_ID = "subject_id"
# Subject counts in a bundle's meta that a subset updates: pipeline 1 writes
# ``N_subs_total`` (bcx_export_ec); ``N_subjects`` / ``n_subjects`` are kept for
# metas that carry them.
COUNT_KEYS: tuple[str, ...] = ("N_subs_total", "N_subjects", "n_subjects")


class BundleError(Exception):
    """An export bundle is missing files or fails a consistency check."""


@dataclass(frozen=True)
class RoiSetBundle:
    """One ROI set loaded from one pipeline-1 export folder.

    Attributes
    ----------
    label:        ROI-set label (e.g. ``"whole_brain"``).
    source_dir:   the ``export/`` directory the bundle was read from.
    meta:         parsed ``<label>_meta.json``.
    matrices:     ``{key: DataFrame}`` for each matrix present on disk (always at
                  least ``"ec"``). Each is subjects × connections, indexed by
                  ``subject_id``, columns = ``conn_labels`` (assigned by position
                  from ``meta.roi_names``). Unavailable subjects are all-NaN rows.
    qc:           ``qc_metrics_`` indexed by ``subject_id`` — the single source of
                  truth for per-subject scalars (tiers, inclusion, cc, ranks,
                  ``sh_available`` …).
    conn_labels:  connection labels in column order (column-major ``A(:)``),
                  derived from ``meta.roi_names``.
    """

    label: str
    source_dir: Path
    meta: dict
    matrices: dict[str, pd.DataFrame]
    qc: pd.DataFrame
    conn_labels: list[str]

    @property
    def n_subjects(self) -> int:
        return self.qc.shape[0]

    @property
    def n_connections(self) -> int:
        return len(self.conn_labels)

    @property
    def subject_ids(self) -> list[str]:
        return list(self.qc.index)


def subset_bundle(bundle: RoiSetBundle, ids, *, record_key: str, record) -> RoiSetBundle:
    """``bundle`` restricted to ``ids``, in BUNDLE order; values untouched.

    Every matrix and ``qc`` keep only those rows; the meta's subject counts
    (:data:`COUNT_KEYS`, where present) become ``len(ids)``, and ``meta[record_key]``
    = a deep copy of ``record`` says why (callers keep their own key — ``outcome``,
    ``motion_exclusion``, ``subsample`` … — so existing manifests stay comparable).
    An id outside the bundle, or a repeated id, is a :class:`BundleError`.
    """
    want = list(ids)
    if len(set(want)) != len(want):
        raise BundleError(f"subset_bundle: {len(want) - len(set(want))} repeated id(s)")
    known = set(bundle.subject_ids)
    unknown = [s for s in want if s not in known]
    if unknown:
        raise BundleError(f"subset_bundle: {len(unknown)} id(s) are not subjects of bundle {bundle.label!r}")
    keep = set(want)
    rows = [s for s in bundle.subject_ids if s in keep]
    meta = copy.deepcopy(bundle.meta)
    for key in COUNT_KEYS:
        if key in meta:
            meta[key] = len(rows)
    meta[record_key] = copy.deepcopy(record)
    return RoiSetBundle(
        label=bundle.label,
        source_dir=bundle.source_dir,
        meta=meta,
        matrices={k: df.loc[rows] for k, df in bundle.matrices.items()},
        qc=bundle.qc.loc[rows],
        conn_labels=list(bundle.conn_labels),
    )


def discover_roi_sets(folder: str | Path) -> list[str]:
    """ROI-set labels available in a folder, from ``ec_<label>.parquet``.

    ``folder`` may be a pipeline-1 output dir (containing ``export/``) or the
    ``export/`` dir itself.
    """
    exp = _resolve_export_dir(folder)
    prefix, suffix = "ec_", ".parquet"
    return sorted(
        p.name[len(prefix):-len(suffix)] for p in exp.glob("ec_*.parquet")
    )


def load_roi_set(folder: str | Path, label: str) -> RoiSetBundle:
    """Load one ROI set's bundle, validating row and column alignment."""
    exp = _resolve_export_dir(folder)

    meta_path = exp / f"{label}_meta.json"
    if not meta_path.is_file():
        raise BundleError(f"missing meta: {meta_path}")
    meta = json.loads(meta_path.read_text())

    # qc_metrics is the source of truth for subject order.
    qc_path = exp / f"qc_metrics_{label}.csv"
    if not qc_path.is_file():
        raise BundleError(f"missing qc_metrics: {qc_path}")
    qc = pd.read_csv(qc_path, dtype={_ID: str})
    _require_column(qc, _ID, qc_path)
    # subject_id is text, never missing: re-read that column with NA parsing
    # off, so an id such as "NA" or "null" is not turned into NaN (the other
    # columns keep pandas' NA parsing: NaN is written as "NaN" there).
    qc[_ID] = pd.read_csv(qc_path, usecols=[_ID], dtype=str, na_filter=False)[_ID]
    subject_order = qc[_ID].tolist()
    n_rep = len(subject_order) - len(set(subject_order))
    if n_rep:
        raise BundleError(
            f"{qc_path.name}: subject_id is not unique ({n_rep} repeated row(s) among "
            f"{len(subject_order)}); it is the bundle's join key (bundle format §1.3). "
            f"Pipeline 1 refuses such a run; re-export it with distinct ids"
        )
    qc = qc.set_index(_ID)

    # Connection identity/order comes from meta.roi_names + the fixed
    # vectorisation — comma-safe, unlike the hand-rolled labels sidecar.
    conn_labels = _conn_labels_from_meta(meta, label)

    matrices: dict[str, pd.DataFrame] = {}
    for key in MATRIX_KEYS:
        mpath = exp / f"{key}_{label}.parquet"
        if mpath.is_file():
            matrices[key] = _read_matrix(mpath, subject_order, conn_labels)
    if "ec" not in matrices:
        raise BundleError(
            f"no ec_{label}.parquet in {exp} — cannot load a bundle without EC"
        )

    # A matrix the meta declares but does not ship is an inconsistency.
    declared = set(meta.get("available_matrices", []))
    missing = declared - set(matrices)
    if missing:
        raise BundleError(
            f"{label}: meta declares {sorted(missing)} but the file(s) are "
            f"absent in {exp}"
        )

    return RoiSetBundle(
        label=label,
        source_dir=exp,
        meta=meta,
        matrices=matrices,
        qc=qc,
        conn_labels=conn_labels,
    )


def load_folder(folder: str | Path) -> dict[str, RoiSetBundle]:
    """Load every ROI set found in a folder, keyed by label."""
    exp = _resolve_export_dir(folder)
    return {label: load_roi_set(exp, label) for label in discover_roi_sets(exp)}


# --- internals --------------------------------------------------------------

def _resolve_export_dir(folder: str | Path) -> Path:
    """Accept an output dir (with ``export/``) or the ``export/`` dir itself."""
    p = Path(folder)
    exp = p / "export"
    if exp.is_dir():
        return exp
    if p.name == "export" or any(p.glob("ec_*.parquet")):
        return p
    raise BundleError(
        f"no export bundle at {p} (looked for {p}/export/ and ec_*.parquet)"
    )


def _conn_labels_from_meta(meta: dict, label: str) -> list[str]:
    """Derive connection labels from ``meta.roi_names`` + the fixed vectorisation.

    Column-major ``A(:)`` (source-grouped): for source ``j`` (outer) and target
    ``i`` (inner), connection ``roi_names[j]->roi_names[i]`` — matching
    ``bcx_connection_labels`` and the positional Parquet columns ``c1..cN²``.
    ``roi_names`` is JSON-encoded, so it is comma/quote-safe; that is why the
    loader uses it rather than the unquoted ``ec_<label>_labels.csv`` sidecar.
    """
    rois = meta.get("roi_names")
    if not rois:
        raise BundleError(
            f"{label}: meta.roi_names is missing/empty — it is the authoritative "
            f"source of connection labels (see the bundle format, docs/bundle_format.md §1.3)"
        )
    if len(set(rois)) != len(rois):
        raise BundleError(f"{label}: meta.roi_names has duplicates; labels would collide")
    labels = [f"{src}->{tgt}" for src in rois for tgt in rois]  # source outer, target inner
    n_meta = meta.get("N_connections")
    if n_meta is not None and n_meta != len(labels):
        raise BundleError(
            f"{label}: meta N_connections={n_meta} but roi_names ({len(rois)}) "
            f"implies {len(labels)} (= N_ROIs²)"
        )
    return labels


def _read_matrix(
    path: Path, subject_order: list[str], conn_labels: list[str]
) -> pd.DataFrame:
    """Read one matrix, check row alignment, and assign labels by position."""
    df = pd.read_parquet(path)
    _require_column(df, _ID, path)
    if df.columns[0] != _ID:
        raise BundleError(f"{path.name}: '{_ID}' must be the first column")
    df[_ID] = df[_ID].astype(str)
    if df[_ID].tolist() != subject_order:
        raise BundleError(
            f"{path.name}: subject_id order does not match qc_metrics "
            f"(row alignment is the bundle's core invariant)"
        )
    df = df.set_index(_ID)

    n_cols, n_labels = df.shape[1], len(conn_labels)
    if n_cols != n_labels:
        raise BundleError(
            f"{path.name}: {n_cols} connection columns but roi_names implies "
            f"{n_labels} (columns are positional; counts must match)"
        )
    # Positional rename: column k (0-based) ↔ connection k from meta.roi_names.
    # Stored names (c1..cN, or full labels in older bundles) are not consulted.
    df.columns = list(conn_labels)
    return df


def _require_column(df: pd.DataFrame, col: str, path: Path) -> None:
    if col not in df.columns:
        raise BundleError(f"{path.name}: missing required column '{col}'")
