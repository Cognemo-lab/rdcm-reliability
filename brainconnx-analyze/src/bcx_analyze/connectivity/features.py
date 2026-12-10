"""Feature-block assembly — bundles → AnalysisDataset (interface ②, adapter side).

Partitions a ROI set's N² connections into feature blocks and stacks two folders
into a two-group :class:`AnalysisDataset`:

  - ``ec_self``    — EC diagonal (self-connections), gated by ``include_group_diag``
  - ``ec_offdiag`` — EC off-diagonal (between-ROI), gated by ``include_group_offdiag``
  - ``fc``         — FC off-diagonal, parallel to ``ec_offdiag`` (D14), same gate
  - ``ec_asym``    — EC off-diagonal split into **unordered ROI pairs**, the
                     directional difference ``EC[a->b] − EC[b->a]`` (D15)
  - ``ec_sym``     — the same pairs, the common mode ``(EC[a->b] + EC[b->a]) / 2``
  - ``ec_within``  — on a **grouped** bundle only (D13): the K diagonal entries of
                     the grouped EC matrix = each group's mean within-group
                     between-ROI edge, for groups of size ≥ 2; gated by
                     ``include_group_offdiag`` (they are off-diagonal ROI edges)
  - ``fc_within``  — the FC twin of ``ec_within`` (halves ``fc1``/``fc2``)
  - ``ec_self_group`` — on a **grouped** bundle only (D32): per group, the mean of
                     its member ROIs' own self-connections (bundle matrices
                     ``ec_gself`` / ``a1_gself`` / ``a2_gself`` written by
                     ``group_bundle``); every group, singletons included (a
                     singleton's value is its one ROI); gated by
                     ``include_group_diag`` like ``ec_self``

**Grouped bundles (D13).** :func:`~bcx_analyze.connectivity.grouping.group_bundle`
averages a bundle over anatomical ROI groups and returns an ordinary
:class:`RoiSetBundle` whose ``roi_names`` are the K group names and whose
``meta["grouping"]`` records the mapping. ``ec_offdiag`` / ``fc`` / ``ec_asym`` /
``ec_sym`` need no special case on it (K(K−1) directed, K(K−1)/2 pairs). Its
diagonal, however, is a *within-group mean of between-ROI edges*, not a
self-connection — so ``ec_self`` **refuses** a grouped bundle (self-connections
were dropped by grouping) and the two ``*_within`` blocks **require** one (on an
ungrouped bundle the diagonal is self-connections / FC = 1). A singleton group
has no within-group edge (NaN diagonal) and is excluded from the within blocks.
The grouped *self-connections* travel separately, as ``ec_self_group`` (D32),
which is not the grouped diagonal and keeps singleton groups.
Both folders must carry the same ``meta.grouping``. Which blocks a run analyses
is chosen by component (EC off-diagonal / EC self / FC) in
:mod:`bcx_analyze.connectivity.components`.

Blocks are never pooled and can legitimately have different N (D14). Reliability
side data (split-half) travels as the ``half1`` / ``half2`` aux channels —
``a1``/``a2`` for EC blocks, ``fc1``/``fc2`` for FC — so one reliability filter
serves every block.

**Pair blocks (D15).** The symmetric part of EC correlates strongly with FC while the
antisymmetric part is orthogonal to FC by construction (design note D15), so the
two are exposed as separate blocks. For every unordered pair ``{a, b}``
with ``a`` *before* ``b`` in ``meta.roi_names``:

    ec_asym[a, b] = EC["a->b"] − EC["b->a"]        # positive ⇒ a->b is the stronger direction
    ec_sym[a, b]  = (EC["a->b"] + EC["b->a"]) / 2

giving P = N(N−1)/2 features. The transform is applied identically to the EC
matrix and to each split half, so the derived halves are the pair block's
reliability aux. A pair's ``feature_id`` is ``"a<>b"`` (never containing
``"->"``); ROI names may contain commas, spaces and hyphens, so the pair is
carried in ``feature_meta`` (``roi_source = a``, ``roi_target = b``,
``is_diagonal = False``) rather than parsed back out of the id. That schema is
identical to the other blocks', which is what lets the runners echo it and NBS
build its graph without special cases.

Subject inclusion is per-condition (each folder is QC'd separately). For a paired
design we intersect ``include_group_<partition>`` across folders — keeping the
paired structure and reporting the differential exclusion (§7). For a disjoint
(unpaired) design each folder contributes its own usable subjects. An inclusion
cell must be 0, 1, true or false: a blank or any other value raises rather than
being read as "included".
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bcx_analyze.connectivity.bundle import RoiSetBundle
from bcx_analyze.core.dataset import AnalysisDataset

SEP = "->"          # directed connection label: "src->tgt"
PAIR_SEP = "<>"     # unordered pair feature id: "a<>b" (a before b in roi_names)
PAIR_KINDS = ("asym", "sym")


@dataclass(frozen=True)
class BlockSpec:
    name: str
    matrix: str          # bundle matrix supplying X
    partition: str       # 'self' | 'offdiag'
    inclusion: str       # qc_metrics column gating group inclusion
    half1: str           # bundle matrix for reliability half 1
    half2: str           # bundle matrix for reliability half 2
    combine: str | None = None   # None: raw connections; 'asym' | 'sym': pair transform (D15)
    grouped: bool | None = None  # None: any bundle; True: requires meta.grouping; False: refuses it (D13)
    singletons: bool = False     # grouped diagonal block: keep singleton groups (ec_self_group, D32)


BLOCKS: dict[str, BlockSpec] = {
    "ec_self":    BlockSpec("ec_self",    "ec", "self",    "include_group_diag",    "a1",  "a2", grouped=False),
    "ec_offdiag": BlockSpec("ec_offdiag", "ec", "offdiag", "include_group_offdiag", "a1",  "a2"),
    "fc":         BlockSpec("fc",         "fc", "offdiag", "include_group_offdiag", "fc1", "fc2"),
    "ec_asym":    BlockSpec("ec_asym",    "ec", "offdiag", "include_group_offdiag", "a1",  "a2", combine="asym"),
    "ec_sym":     BlockSpec("ec_sym",     "ec", "offdiag", "include_group_offdiag", "a1",  "a2", combine="sym"),
    "ec_within":  BlockSpec("ec_within",  "ec", "self",    "include_group_offdiag", "a1",  "a2", grouped=True),
    "fc_within":  BlockSpec("fc_within",  "fc", "self",    "include_group_offdiag", "fc1", "fc2", grouped=True),
    "ec_self_group": BlockSpec("ec_self_group", "ec_gself", "self", "include_group_diag",
                               "a1_gself", "a2_gself", grouped=True, singletons=True),
}

PAIR_BLOCKS: tuple[str, ...] = tuple(n for n, s in BLOCKS.items() if s.combine is not None)
# Explicit, not derived from grouped=True: ec_self_group is grouped but is not a
# within-group (between-ROI edge) block.
WITHIN_BLOCKS: tuple[str, ...] = ("ec_within", "fc_within")
SELF_BLOCKS: tuple[str, ...] = ("ec_self", "ec_self_group")   # ROI / group self-connections (D32)


DEFAULT_FOLDER_LABELS: tuple[str, str] = ("0", "1")
"""The two conditions' default labels: the first folder (``y = 0``) and the second (``y = 1``).

Effects are always second − first. A per-session covariate table (interface ① §1.8) is keyed
by these labels: pass ``folder_labels=`` to match the table's ``condition`` values."""

# ExclusionReport / manifest keys before the R101 rename (0.1.0): the first folder was
# "low", the second "high". Readers of old manifests map them with exclusion_field().
_OLD_CONDITION_NAMES = ("low", "high")


class AssemblyWarning(UserWarning):
    """A block assembled, but something the user should know was dropped or is missing.

    Raised (as a warning, never an error) when a paired design drops subjects that are
    not in both folders (D24) and when a folder has no split halves for the block (its
    reliability is then NaN). Counts only; the ids are in the manifest's exclusion report.
    """


@dataclass
class ExclusionReport:
    """Who entered a block and who was dropped, and why (§7).

    ``*_0`` is the first folder (``y = 0``), ``*_1`` the second (``y = 1``).
    ``no_split_halves`` lists the folder label(s) with no split halves for the block
    (its reliability column is then all NaN).
    """

    block: str
    inclusion: str
    design: str                # 'paired' | 'unpaired'
    n_included_subjects: int
    n_samples: int
    only_in_0: list[str]       # present in folder 0, absent in folder 1 (differential presence)
    only_in_1: list[str]
    unusable_0: list[str]      # (shared) subjects not include_group in folder 0
    unusable_1: list[str]
    no_split_halves: list[str] = field(default_factory=list)


def exclusion_field(report: dict, field_name: str, condition: int) -> list:
    """``report[<field_name>_<condition>]`` from an exclusion-report dict, old or new.

    ``field_name`` is ``"only_in"`` or ``"unusable"``, ``condition`` 0 or 1. Manifests
    written before the R101 rename carry ``<field_name>_low`` / ``_high``; both forms read.
    """
    new = f"{field_name}_{condition}"
    if new in report:
        return report[new]
    old = f"{field_name}_{_OLD_CONDITION_NAMES[condition]}"
    if old in report:
        return report[old]
    raise KeyError(new)


def partition_columns(conn_labels: list[str]) -> dict[str, list[str]]:
    """Split connection labels into ``self`` (diagonal) and ``offdiag``."""
    self_cols: list[str] = []
    off_cols: list[str] = []
    for lbl in conn_labels:
        parts = lbl.split(SEP)
        if len(parts) != 2:
            raise ValueError(f"connection label {lbl!r} is not 'src{SEP}tgt'")
        (self_cols if parts[0] == parts[1] else off_cols).append(lbl)
    return {"self": self_cols, "offdiag": off_cols}


# --- pair blocks (D15) --------------------------------------------------------

def roi_pairs(roi_names) -> list[tuple[str, str]]:
    """Unordered ROI pairs ``(a, b)`` with ``a`` before ``b`` in ``roi_names``.

    Order is ``a`` outer, ``b`` inner — the column order of every pair block.
    """
    rois = list(roi_names)
    if len(set(rois)) != len(rois):
        raise ValueError("roi_names has duplicates; pairs would be ambiguous")
    return [(a, b) for i, a in enumerate(rois) for b in rois[i + 1:]]


def pair_id(a: str, b: str) -> str:
    """The pair block's ``feature_id`` for ROIs ``a`` (earlier) and ``b``."""
    return f"{a}{PAIR_SEP}{b}"


def pair_transform(df: pd.DataFrame, roi_names, kind: str) -> pd.DataFrame:
    """Fold a subjects × directed-connections frame into subjects × ROI pairs.

    ``df`` columns are ``"src->tgt"`` labels (at least every off-diagonal one;
    extra columns such as the diagonal are ignored). For each pair ``(a, b)`` from
    :func:`roi_pairs`, ``kind="asym"`` gives ``df["a->b"] − df["b->a"]`` and
    ``kind="sym"`` gives ``(df["a->b"] + df["b->a"]) / 2``. The result keeps
    ``df``'s index; its columns are :func:`pair_id` in ``roi_pairs`` order. NaN
    propagates, so an all-NaN subject row stays all-NaN.
    """
    if kind not in PAIR_KINDS:
        raise ValueError(f"kind must be one of {PAIR_KINDS}, got {kind!r}")
    pairs = roi_pairs(roi_names)
    ab_cols = [f"{a}{SEP}{b}" for a, b in pairs]
    ba_cols = [f"{b}{SEP}{a}" for a, b in pairs]
    missing = [c for c in ab_cols + ba_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} directed connection(s) needed for the pair transform are "
            f"absent from the frame, e.g. {missing[:5]}"
        )
    ab = df[ab_cols].to_numpy(dtype=float)
    ba = df[ba_cols].to_numpy(dtype=float)
    vals = ab - ba if kind == "asym" else (ab + ba) / 2.0
    return pd.DataFrame(vals, index=df.index, columns=[pair_id(a, b) for a, b in pairs])


def symmetry_r(bundle: RoiSetBundle, matrix: str = "ec") -> pd.Series:
    """Per-subject Pearson r between the upper and lower triangles of ``matrix``.

    For each subject, correlates the vector ``EC["a->b"]`` with ``EC["b->a"]``
    over every unordered pair — the adapter-side twin of pipeline 1's
    ``uppertri_lowertri_corr`` (``symmetry_mean_r`` in the human manifest), the
    quantity D15 says to gate the asymmetry block on. Pairs where either
    direction is non-finite are skipped; a subject with fewer than two finite
    pairs, or a zero-variance triangle, gets NaN (so an all-NaN row is NaN).
    Indexed by ``subject_id`` in bundle order.
    """
    if matrix not in bundle.matrices:
        raise ValueError(f"bundle {bundle.label!r} has no {matrix!r} matrix")
    df = bundle.matrices[matrix]
    pairs = roi_pairs(_roi_names(bundle))
    ab = df[[f"{a}{SEP}{b}" for a, b in pairs]].to_numpy(dtype=float)
    ba = df[[f"{b}{SEP}{a}" for a, b in pairs]].to_numpy(dtype=float)

    out = np.full(len(df), np.nan)
    for i in range(len(df)):
        ok = np.isfinite(ab[i]) & np.isfinite(ba[i])
        if ok.sum() < 2:
            continue
        x, y = ab[i, ok], ba[i, ok]
        if x.std() == 0.0 or y.std() == 0.0:
            continue
        out[i] = float(np.corrcoef(x, y)[0, 1])
    return pd.Series(out, index=df.index, name="symmetry_r")


def symmetry_summary(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
) -> dict[str, dict]:
    """JSON-able ``{folder_label: {"mean_r", "median_r", "n"}}`` of :func:`symmetry_r`.

    Computed over the subjects with a finite r (``n`` counts them); ``mean_r`` /
    ``median_r`` are ``None`` when no subject qualifies. Echoed into every runner's
    manifest as ``"ec_symmetry"`` so a pair-block result travels with the symmetry
    context it should be read against (D15). On a grouped bundle (D13,
    ``meta.grouping``) this is the **group-level** symmetry r — the correlation
    between ``G[h->g]`` and ``G[g->h]`` over group pairs, not the ROI-level one.
    """
    return {label: symmetry_stats(bundle)
            for label, bundle in zip(folder_labels, (bundle_0, bundle_1))}


def symmetry_stats(bundle: RoiSetBundle) -> dict:
    """One bundle's ``{"mean_r", "median_r", "n"}`` of :func:`symmetry_r` (see :func:`symmetry_summary`)."""
    r = symmetry_r(bundle).to_numpy(dtype=float)
    finite = r[np.isfinite(r)]
    return {
        "mean_r": float(finite.mean()) if finite.size else None,
        "median_r": float(np.median(finite)) if finite.size else None,
        "n": int(finite.size),
    }


# --- assembly ------------------------------------------------------------------

def assemble_two_group(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle,
    block: str | BlockSpec,
    *,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
) -> tuple[AnalysisDataset, ExclusionReport]:
    """Stack two folders into a two-group AnalysisDataset for one feature block.

    ``bundle_0`` is the first folder (``y = 0``), ``bundle_1`` the second (``y = 1``);
    every two-group effect is second − first. The design is **paired** when the two
    folders share any subject id (D24): every subject not in both is then dropped (an
    :class:`AssemblyWarning` gives the counts; the ids are in the report). Two separate
    cohorts must therefore not reuse ids. A folder without the block's split halves
    leaves the block without reliability (an :class:`AssemblyWarning` names it).
    """
    spec = block_spec(block)
    cols, roi_names = _resolve_block(spec, bundle_0, bundle_1)

    ids_0 = set(bundle_0.subject_ids)
    ids_1 = set(bundle_1.subject_ids)
    shared = ids_0 & ids_1
    design = "paired" if shared else "unpaired"

    usable_0 = set(_usable_ids(bundle_0, spec.inclusion))
    usable_1 = set(_usable_ids(bundle_1, spec.inclusion))

    if design == "paired":
        included = [
            sid for sid in bundle_0.subject_ids
            if sid in shared and sid in usable_0 and sid in usable_1
        ]
        rows_0, rows_1 = included, included
        _warn_unshared(ids_0 - ids_1, ids_1 - ids_0, folder_labels)
    else:
        rows_0 = [sid for sid in bundle_0.subject_ids if sid in usable_0]
        rows_1 = [sid for sid in bundle_1.subject_ids if sid in usable_1]
        included = rows_0 + rows_1

    if not rows_0 and not rows_1:
        raise ValueError(
            f"no usable subjects for block {spec.name!r} "
            f"(inclusion={spec.inclusion!r}, design={design})"
        )

    def frame(bundle: RoiSetBundle, matrix_key: str) -> pd.DataFrame:
        return _block_frame(bundle, matrix_key, spec, cols, roi_names)

    X = np.vstack([
        frame(bundle_0, spec.matrix).loc[rows_0].to_numpy(float),
        frame(bundle_1, spec.matrix).loc[rows_1].to_numpy(float),
    ])

    aux: dict[str, np.ndarray] = {}
    no_halves = [lab for lab, b in zip(folder_labels, (bundle_0, bundle_1)) if not _has_halves(b, spec)]
    if not no_halves:
        for name, mk in (("half1", spec.half1), ("half2", spec.half2)):
            aux[name] = np.vstack([
                frame(bundle_0, mk).loc[rows_0].to_numpy(float),
                frame(bundle_1, mk).loc[rows_1].to_numpy(float),
            ])
    else:
        _warn_no_halves(spec, no_halves)

    y = np.array([0] * len(rows_0) + [1] * len(rows_1))
    groups = np.array(rows_0 + rows_1, dtype=object)
    sample_meta = pd.DataFrame({
        "subject_id": rows_0 + rows_1,
        "source_folder": [folder_labels[0]] * len(rows_0) + [folder_labels[1]] * len(rows_1),
        "group": y,
    })
    feature_meta = _block_feature_meta(spec, cols, roi_names)

    dataset = AnalysisDataset(
        X=X, y=y, groups=groups, aux=aux,
        feature_meta=feature_meta, sample_meta=sample_meta,
        task="classification",
    )
    report = ExclusionReport(
        block=spec.name,
        inclusion=spec.inclusion,
        design=design,
        n_included_subjects=len(set(included)),
        n_samples=X.shape[0],
        only_in_0=sorted(ids_0 - ids_1),
        only_in_1=sorted(ids_1 - ids_0),
        unusable_0=sorted((shared or ids_0) - usable_0),
        unusable_1=sorted((shared or ids_1) - usable_1),
        no_split_halves=[str(lab) for lab in no_halves],
    )
    return dataset, report


def assemble_one_group(
    bundle: RoiSetBundle,
    block: str | BlockSpec,
    *,
    label: str = "single",
) -> tuple[AnalysisDataset, ExclusionReport]:
    """One folder's usable subjects as a single-condition AnalysisDataset for one block.

    The one-bundle twin of :func:`assemble_two_group` for analyses with no
    condition contrast (behavioural PLSC on one session or one cohort). The block
    is resolved exactly as there (D13 grouping rules, D15 pair transform, split
    halves as ``half1`` / ``half2`` aux); rows are the subjects with
    ``include_group_<partition>`` in bundle order. ``y`` is all zeros (a single
    condition code, so per-condition reliability works unchanged),
    ``sample_meta.source_folder`` is ``label``, ``task`` is ``"regression"`` (a
    continuous outcome is attached by the caller). The report's ``design`` is
    ``"single"``; its ``*_1`` fields are empty.
    """
    spec = block_spec(block)
    cols, roi_names = _resolve_block(spec, bundle, bundle)
    usable = set(_usable_ids(bundle, spec.inclusion))
    rows = [sid for sid in bundle.subject_ids if sid in usable]
    if not rows:
        raise ValueError(f"no usable subjects for block {spec.name!r} (inclusion={spec.inclusion!r})")

    X = _block_frame(bundle, spec.matrix, spec, cols, roi_names).loc[rows].to_numpy(float)
    aux: dict[str, np.ndarray] = {}
    if _has_halves(bundle, spec):
        for name, mk in (("half1", spec.half1), ("half2", spec.half2)):
            aux[name] = _block_frame(bundle, mk, spec, cols, roi_names).loc[rows].to_numpy(float)
    n = len(rows)
    dataset = AnalysisDataset(
        X=X, y=np.zeros(n, dtype=int), groups=np.array(rows, dtype=object), aux=aux,
        feature_meta=_block_feature_meta(spec, cols, roi_names),
        sample_meta=pd.DataFrame({"subject_id": rows, "source_folder": [label] * n, "group": 0}),
        task="regression",
    )
    report = ExclusionReport(
        block=spec.name, inclusion=spec.inclusion, design="single",
        n_included_subjects=n, n_samples=n, only_in_0=[], only_in_1=[],
        unusable_0=sorted(set(bundle.subject_ids) - usable), unusable_1=[],
        no_split_halves=[] if _has_halves(bundle, spec) else [label],
    )
    return dataset, report


def assemble_all_blocks(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle,
    blocks: tuple[str, ...] = ("ec_self", "ec_offdiag", "fc"),
    **kwargs,
) -> dict[str, tuple[AnalysisDataset, ExclusionReport]]:
    """Assemble every requested block; returns ``{block: (dataset, report)}``.

    The default covers the three raw blocks. Note ``ec_self`` and the D13
    ``*_within`` blocks are mutually exclusive by bundle kind (ungrouped vs
    grouped), so ``tuple(BLOCKS)`` cannot succeed on any bundle; pick the
    applicable set explicitly.
    """
    return {b: assemble_two_group(bundle_0, bundle_1, b, **kwargs) for b in blocks}


def block_spec(block: str | BlockSpec) -> BlockSpec:
    """The :class:`BlockSpec` of ``block``; an unknown name raises a ValueError listing the known blocks."""
    if isinstance(block, BlockSpec):
        return block
    check_block_names((block,))
    return BLOCKS[block]


def check_block_names(blocks) -> None:
    """Raise a ValueError naming every unknown block and the known ones (R103)."""
    unknown = [b for b in blocks if b not in BLOCKS]
    if unknown:
        raise ValueError(f"unknown block(s) {unknown}; known: {list(BLOCKS)}")


# --- internals --------------------------------------------------------------

def _warn_unshared(only_0: set, only_1: set, folder_labels) -> None:
    if not (only_0 or only_1):
        return
    warnings.warn(
        f"paired design (the folders share subject ids, D24): {len(only_0)} subject(s) only in "
        f"folder {folder_labels[0]!r} and {len(only_1)} only in folder {folder_labels[1]!r} are "
        "dropped; their ids are in the manifest's exclusion_report (only_in_0 / only_in_1). Two "
        "separate cohorts must not reuse subject ids",
        AssemblyWarning, stacklevel=3,
    )


def _warn_no_halves(spec: BlockSpec, labels) -> None:
    warnings.warn(
        f"block {spec.name!r}: folder(s) {[str(x) for x in labels]} have no split halves "
        f"({spec.half1!r} / {spec.half2!r}), so the block has no reliability (reliability_icc_c "
        "and disattenuation_ceiling are NaN; the manifest's exclusion_report lists the folder "
        "under no_split_halves)",
        AssemblyWarning, stacklevel=3,
    )


def _resolve_block(
    spec: BlockSpec, bundle_0: RoiSetBundle, bundle_1: RoiSetBundle
) -> tuple[list[str], list[str] | None]:
    """The block's connection columns and (pair blocks) ``roi_names``; D13 rules enforced."""
    grouping = _check_grouping(bundle_0, bundle_1, spec)   # D13, before the label check: a clearer error
    if bundle_0.conn_labels != bundle_1.conn_labels:
        raise ValueError("conn_labels differ across folders; ROI sets are not comparable")
    cols = partition_columns(bundle_0.conn_labels)[spec.partition]
    if spec.grouped is True:
        # Grouped diagonal block. Within-group blocks drop singleton groups (their
        # diagonal is NaN — no within-group edge exists); ec_self_group keeps them
        # (a singleton's self-connection mean is its one ROI's).
        sizes = grouping["group_sizes"]
        cols = [f"{g}{SEP}{g}" for g in grouping["group_names"]
                if spec.singletons or sizes[g] >= 2]
        if not cols:
            raise ValueError(
                f"block {spec.name!r}: every group is a singleton (sizes {sizes}); "
                f"there are no within-group edges to average"
            )

    roi_names: list[str] | None = None
    if spec.combine is not None:
        if spec.partition != "offdiag":
            raise ValueError(
                f"block {spec.name!r}: the pair transform applies to the off-diagonal "
                f"partition only, got {spec.partition!r}"
            )
        # conn_labels are derived from roi_names, so equal labels ⇒ equal roi_names.
        roi_names = _roi_names(bundle_0)
    return cols, roi_names


def _block_frame(bundle: RoiSetBundle, matrix_key: str, spec: BlockSpec,
                 cols: list[str], roi_names: list[str] | None) -> pd.DataFrame:
    # One path for X and for each split half: the pair transform (if any) is
    # applied identically, so the derived halves are the block's reliability aux.
    df = _block_matrix(bundle, matrix_key, cols)
    if spec.combine is None:
        return df
    return pair_transform(df, roi_names, spec.combine)


def _block_feature_meta(spec: BlockSpec, cols: list[str], roi_names: list[str] | None) -> pd.DataFrame:
    return _feature_meta(cols) if spec.combine is None else _pair_feature_meta(roi_names)


def _roi_names(bundle: RoiSetBundle) -> list[str]:
    rois = list(bundle.meta.get("roi_names") or [])
    if not rois:
        raise ValueError(f"bundle {bundle.label!r} has no meta.roi_names")
    return rois


def _check_grouping(
    bundle_0: RoiSetBundle, bundle_1: RoiSetBundle, spec: BlockSpec
) -> dict | None:
    """Enforce D13's bundle-kind rules; returns the shared ``meta.grouping`` (or None)."""
    lo = bundle_0.meta.get("grouping")
    hi = bundle_1.meta.get("grouping")
    if lo != hi:
        raise ValueError(
            "meta.grouping differs across folders "
            f"(folder 0: {_grouping_brief(lo)}, folder 1: {_grouping_brief(hi)}); "
            "both bundles must be grouped with the same group file"
        )
    if spec.grouped is False and lo is not None:
        raise ValueError(
            f"block {spec.name!r} is not defined on a grouped bundle: ROI "
            f"self-connections were dropped by grouping (K={lo.get('K')} from "
            f"{lo.get('file')!r}); the grouped diagonal is the within-group mean — "
            f"use 'ec_within' for that, or the ungrouped bundle for self-connections "
            f"(or 'ec_self_group' for the per-group mean of the ROI self-connections, D32)"
        )
    if spec.grouped is True and lo is None:
        raise ValueError(
            f"block {spec.name!r} requires a grouped bundle (meta.grouping, via "
            f"group_bundle): on an ungrouped bundle the diagonal is ROI "
            f"self-connections / FC = 1, not a within-group mean"
        )
    return lo


def _grouping_brief(g: dict | None) -> str:
    if g is None:
        return "ungrouped"
    return f"K={g.get('K')} from {g.get('file')!r}"


def _usable_ids(bundle: RoiSetBundle, inclusion: str) -> list[str]:
    if inclusion not in bundle.qc.columns:
        raise ValueError(f"qc_metrics for {bundle.label!r} has no column {inclusion!r}")
    col = _inclusion_flags(bundle.qc[inclusion], bundle.label, inclusion)
    return [sid for sid in bundle.subject_ids if bool(col.loc[sid])]


def strict_flags(values: pd.Series) -> pd.Series:
    """A flag column read strictly: 0 / 1 / true / false (any case) → bool, anything else → None.

    ``"False"`` read from a CSV is False (a plain ``astype(bool)`` makes it True); a blank,
    NaN or any other value is None for the caller to refuse.
    """
    def flag(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, str):
            token = v.strip().lower()
            return True if token in ("1", "true") else False if token in ("0", "false") else None
        if isinstance(v, (int, float, np.integer, np.floating)) and v in (0, 1):   # NaN is not
            return bool(v)
        return None

    return values.map(flag).astype(object)


def _inclusion_flags(values: pd.Series, label: str, inclusion: str) -> pd.Series:
    """An inclusion column as bool: 0 / 1 / true / false only; a blank or other value raises."""
    flags = strict_flags(values)
    bad = int(flags.isna().sum())
    if bad:
        raise ValueError(
            f"qc_metrics for {label!r}: inclusion column {inclusion!r} has {bad} cell(s) that are "
            "blank or not 0/1/true/false; every subject needs an explicit inclusion flag")
    return flags.astype(bool)


def _block_matrix(bundle: RoiSetBundle, matrix_key: str, cols: list[str]) -> pd.DataFrame:
    if matrix_key not in bundle.matrices:
        raise ValueError(f"bundle {bundle.label!r} has no {matrix_key!r} matrix")
    return bundle.matrices[matrix_key][cols]


def _has_halves(bundle: RoiSetBundle, spec: BlockSpec) -> bool:
    return spec.half1 in bundle.matrices and spec.half2 in bundle.matrices


def _feature_meta(cols: list[str]) -> pd.DataFrame:
    rows = []
    for lbl in cols:
        s, t = lbl.split(SEP)
        rows.append({"roi_source": s, "roi_target": t, "is_diagonal": s == t})
    return pd.DataFrame(rows, index=pd.Index(cols, name="feature_id"))


def _pair_feature_meta(roi_names) -> pd.DataFrame:
    """Same three columns as :func:`_feature_meta`; ``roi_source`` is the earlier ROI."""
    pairs = roi_pairs(roi_names)
    rows = [{"roi_source": a, "roi_target": b, "is_diagonal": False} for a, b in pairs]
    ids = pd.Index([pair_id(a, b) for a, b in pairs], name="feature_id")
    return pd.DataFrame(rows, index=ids, columns=["roi_source", "roi_target", "is_diagonal"])
