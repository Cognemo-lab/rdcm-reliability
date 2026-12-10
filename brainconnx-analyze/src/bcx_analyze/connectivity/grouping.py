"""ROI-group averaging — the D13 structural reduction (bundle-level, outside CV).

Averages every ROI-level matrix of a :class:`~bcx_analyze.connectivity.bundle.RoiSetBundle`
over anatomical ROI groups, producing an ordinary bundle whose "ROIs" are the K
groups. Because the result is a plain :class:`RoiSetBundle` (with
``meta.roi_names = group_names`` and a ``meta["grouping"]`` record), every
runner takes it by name with no runner change, and the grouping is recorded in
each manifest through the ``source_bundles`` echo of ``bundle.meta``.

**Why outside CV.** A structural reduction (design notes, "where each step
runs"): the transform depends
only on ROI labels and matrix geometry, never on subject data, so it is applied
once in the adapter and is leakage-safe by construction.

**The rule.** For groups ``G1..GK`` and one subject's N×N matrix ``A`` with
``A(i, j)`` the connection from source ROI ``j`` to target ROI ``i``:

    G(g, h) = mean over target ROIs i ∈ g, source ROIs j ∈ h, i ≠ j, of A(i, j)

Only **between-ROI** edges enter: the ROI diagonal (self-connections, or FC's
``1.0``) is never averaged in (D14 keeps self-connections their own partition;
grouping drops them). Off-diagonal group entries (``g ≠ h``) average
``|g|·|h|`` edges; **diagonal** entries (``g = g``) average the ``|g|(|g|−1)``
within-group between-ROI edges and are legitimate features (the ``ec_within`` /
``fc_within`` blocks). A **singleton** group has no within-group edges, so its
diagonal is **NaN** — never a faked value. NaN inputs propagate (plain mean, not
``nanmean``): an all-NaN subject row stays all-NaN, and a sporadic NaN edge makes
every group entry that touches it NaN, so missing data stays loud.

**Implementation.** With the 0/1 membership matrix ``M`` (N×K) and ``A'`` = ``A``
with its diagonal zeroed, the group sums are ``Mᵀ A' M`` and the edge counts are
``Mᵀ (1 − I) M``; the mean is their ratio. Done for all subjects at once with
one ``einsum``. The transform is **linear**, so applying it to the split halves
``a1/a2/fc1/fc2`` yields exactly the grouped halves (the reliability aux comes
for free), and the pair transform commutes with it: ``ec_asym`` of the grouped
bundle equals the group-mean of the ROI-pair asyms.

**Self-connections (D32).** The ROI diagonal is dropped from the averages above,
but it is not discarded: for ``ec`` and its halves ``a1`` / ``a2`` (never ``fc``,
whose diagonal is 1) the per-group mean of the member ROIs' **own** self values,
``S(g) = mean over i ∈ g of A(i, i)``, is written as a further matrix
``ec_gself`` / ``a1_gself`` / ``a2_gself`` in the same grouped K×K layout — the
group mean on the diagonal, NaN off it — which the ``ec_self_group`` block reads.
A singleton group is valid here (its value is its one ROI); NaN propagates
(plain mean). This is *not* the grouped diagonal (``ec_within``): that is the
within-group mean of between-ROI edges.

**Group file** (interface ① §1.9). Either a headerless single-column CSV, one
group label per line, matched to ``meta.roi_names`` **by row order**; or a
two-column ``roi_name,group`` CSV (with that header) matched **by name**; names in
the file that are not in ``meta.roi_names`` are ignored and counted
(``n_extra_names`` — an atlas file may list parcels pipeline 1 dropped at
setup). Group order is the order of
**first appearance in the file** (among the bundle's ROIs) in both variants.
Every other deviation is a hard :class:`GroupingError` naming the offender.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity.bundle import RoiSetBundle

GROUPING_RULE = (
    "mean of between-ROI edges; diagonal = within-group mean; singleton diagonal NaN"
)
SELF_RULE = "group mean of member ROIs' self-connections (diagonal only; singleton = its ROI)"
SELF_SOURCES = ("ec", "a1", "a2")     # matrices whose ROI diagonal is a self-connection (not fc: its diagonal is 1)
GSELF_SUFFIX = "_gself"
_BY_NAME_HEADER = ("roi_name", "group")


class GroupingError(ValueError):
    """A group file is malformed or does not match the bundle's ROIs."""


@dataclass(frozen=True)
class RoiGrouping:
    """ROI → group assignment for one ROI set.

    Attributes
    ----------
    group_names:  the K group labels, in order of first appearance in the file.
    roi_to_group: ``{roi_name: group}`` covering every ROI exactly once.
    sizes:        ``{group: number of ROIs}``.
    source:       the group file's path (recorded in ``meta.grouping.file``).
    n_extra_names: two-column files only — file names absent from ``roi_names``,
                  ignored (recorded in ``meta.grouping.n_extra_names``).
    """

    group_names: list[str]
    roi_to_group: dict[str, str]
    sizes: dict[str, int]
    source: str
    n_extra_names: int = 0

    @property
    def K(self) -> int:
        return len(self.group_names)

    def membership(self, roi_names) -> np.ndarray:
        """0/1 membership matrix ``M`` of shape ``[N, K]``: ``M[i, g] = 1`` iff ROI *i* ∈ group *g*.

        ``roi_names`` must be exactly the ROIs this grouping was built for (any
        order); a mismatch raises.
        """
        rois = list(roi_names)
        _require_same_rois(rois, list(self.roi_to_group), self.source)
        col = {g: k for k, g in enumerate(self.group_names)}
        M = np.zeros((len(rois), self.K), dtype=float)
        for i, r in enumerate(rois):
            M[i, col[self.roi_to_group[r]]] = 1.0
        return M


def load_roi_groups(path: str | Path, roi_names) -> RoiGrouping:
    """Read a ROI-group file against ``roi_names`` (interface ① §1.9).

    The variant is detected from the first line's column count:

    - **1 column, no header** — one group label per line, matched to
      ``roi_names`` by row order. The label count must equal ``len(roi_names)``
      (a header line would just be a wrong count — it is not special-cased).
    - **2 columns, header ``roi_name,group``** — matched by name; every
      ``roi_names`` entry must appear exactly once and no name may repeat. File
      names not in ``roi_names`` are ignored and counted in ``n_extra_names``.

    Blank / whitespace-only lines and empty labels are errors in both variants.
    Labels are stripped of surrounding whitespace. Group order is the order of
    first appearance in the file (deterministic, stable). A UTF-8 byte-order
    mark (Excel's "CSV UTF-8") is ignored.
    """
    p = Path(path)
    rois = list(roi_names)
    if not rois:
        raise GroupingError(f"{p}: roi_names is empty; nothing to group")
    if len(set(rois)) != len(rois):
        raise GroupingError(f"{p}: roi_names has duplicates; grouping would be ambiguous")
    if not p.is_file():
        raise GroupingError(f"group file not found: {p}")

    # utf-8-sig drops the byte-order mark Excel writes at the start of a UTF-8 CSV.
    rows = list(csv.reader(p.read_text(encoding="utf-8-sig").splitlines()))
    if not rows:
        raise GroupingError(f"{p}: group file is empty")
    for lineno, row in enumerate(rows, start=1):
        if not row or all(not f.strip() for f in row):
            raise GroupingError(f"{p}: line {lineno} is blank (blank lines are not allowed)")

    n_cols = len(rows[0])
    n_extra = 0
    if n_cols == 1:
        roi_to_group = _parse_single_column(p, rows, rois)
    elif n_cols == 2:
        roi_to_group, n_extra = _parse_by_name(p, rows, rois)
    else:
        raise GroupingError(
            f"{p}: first line has {n_cols} columns; expected 1 (headerless labels) "
            f"or 2 ({','.join(_BY_NAME_HEADER)})"
        )

    # First-appearance order: single-column → file row order (= roi_names order);
    # by-name → file row order as well (not roi_names order), extra names skipped.
    group_names = list(dict.fromkeys(
        roi_to_group[r] for r in _file_order(rows, n_cols, rois) if r in roi_to_group
    ))
    sizes = {g: 0 for g in group_names}
    for g in roi_to_group.values():
        sizes[g] += 1
    return RoiGrouping(
        group_names=group_names, roi_to_group=roi_to_group, sizes=sizes, source=str(p),
        n_extra_names=n_extra,
    )


def group_bundle(bundle: RoiSetBundle, grouping: RoiGrouping) -> RoiSetBundle:
    """Average every matrix of ``bundle`` over ROI groups → a K-"ROI" bundle.

    Applies the rule in the module docstring to each matrix present
    (``ec, fc, fc1, fc2, a1, a2``), all subjects at once, and adds the D32
    self-connection matrices ``<key>_gself`` for each of ``ec, a1, a2`` present. The result keeps
    ``label``, ``source_dir`` and ``qc`` (inclusion flags are per subject, so they
    pass through unchanged), rebuilds ``conn_labels`` for the K groups in the
    same column-major convention (``"H->G"`` = source group H → target group G),
    and derives ``meta``: ``roi_names = group_names``, ``N_ROIs = K``,
    ``N_connections = K²``, plus ``meta["grouping"]`` recording the file, K, the
    group names/sizes, the ROI → group map, the original ROI names, the rule,
    and ``self_matrices`` / ``self_rule`` for the ``*_gself`` matrices.
    A bundle that already carries ``meta.grouping`` is refused (no double grouping).
    """
    if "grouping" in bundle.meta:
        prev = bundle.meta["grouping"]
        raise GroupingError(
            f"bundle {bundle.label!r} is already grouped (K={prev.get('K')} from "
            f"{prev.get('file')!r}); grouping a grouped bundle is not allowed"
        )
    roi_names = list(bundle.meta.get("roi_names") or [])
    if not roi_names:
        raise GroupingError(f"bundle {bundle.label!r} has no meta.roi_names")

    M = grouping.membership(roi_names)                       # [N, K]
    N, K = M.shape
    group_names = list(grouping.group_names)

    # Edge counts per group pair: |g|·|h| off the diagonal, |g|(|g|−1) on it.
    counts = M.T @ (np.ones((N, N)) - np.eye(N)) @ M          # [K, K]
    counts = np.where(counts > 0, counts, np.nan)              # singleton diagonal → NaN

    matrices: dict[str, pd.DataFrame] = {}
    gself: dict[str, pd.DataFrame] = {}
    grouped_labels = [f"{src}->{tgt}" for src in group_names for tgt in group_names]
    sizes = M.sum(axis=0)                                       # [K], every group ≥ 1 ROI
    for key, df in bundle.matrices.items():
        if list(df.columns) != list(bundle.conn_labels):
            raise GroupingError(
                f"bundle {bundle.label!r}: matrix {key!r} columns do not match conn_labels"
            )
        A = _vectors_to_matrices(df.to_numpy(dtype=float), N)  # [S, N, N], A[s, i, j]
        idx = np.arange(N)
        if key in SELF_SOURCES:
            # D32: carry the ROI self-connections forward before they are zeroed.
            d = A[:, idx, idx]                                  # [S, N]
            d_miss = np.isnan(d)
            s_sum = np.where(d_miss, 0.0, d) @ M                # [S, K]
            s_bad = d_miss.astype(float) @ M
            S_mean = np.where(s_bad > 0, np.nan, s_sum / sizes)
            Gs = np.full((S_mean.shape[0], K, K), np.nan)
            Gs[:, np.arange(K), np.arange(K)] = S_mean
            gself[key + GSELF_SUFFIX] = pd.DataFrame(
                _matrices_to_vectors(Gs), index=df.index, columns=grouped_labels
            )
        A[:, idx, idx] = 0.0                                    # drop ROI self-connections
        # Plain-mean NaN semantics via masking: a NaN edge poisons exactly the
        # group entries whose block contains it (0·NaN would leak it everywhere).
        missing = np.isnan(A)
        sums = np.einsum("ig,sij,jh->sgh", M, np.where(missing, 0.0, A), M)   # [S, K, K]
        n_missing = np.einsum("ig,sij,jh->sgh", M, missing.astype(float), M)
        G = np.where(n_missing > 0, np.nan, sums / counts)       # NaN where no edges / any NaN
        matrices[key] = pd.DataFrame(
            _matrices_to_vectors(G), index=df.index, columns=grouped_labels
        )
    matrices.update(gself)

    meta = copy.deepcopy(bundle.meta)
    meta["roi_names"] = group_names
    meta["N_ROIs"] = K
    meta["N_connections"] = K * K
    if "diagonal" in meta:
        meta["diagonal"] = {
            k: "within-group mean of between-ROI edges (NaN for singleton groups)"
            for k in ("ec", "fc")
        }
        if "ec_gself" in gself:
            meta["diagonal"]["ec_gself"] = SELF_RULE
    meta["grouping"] = {
        "file": grouping.source,
        "K": K,
        "group_names": group_names,
        "group_sizes": dict(grouping.sizes),
        "roi_to_group": dict(grouping.roi_to_group),
        "source_roi_names": roi_names,
        "n_extra_names": grouping.n_extra_names,
        "rule": GROUPING_RULE,
        "self_matrices": list(gself),
        "self_rule": SELF_RULE,
    }
    return RoiSetBundle(
        label=bundle.label,
        source_dir=bundle.source_dir,
        meta=meta,
        matrices=matrices,
        qc=bundle.qc,
        conn_labels=grouped_labels,
    )


# --- vectorisation (column-major A(:), source outer / target inner) ------------

def _vectors_to_matrices(vecs: np.ndarray, n: int) -> np.ndarray:
    """``[S, N²]`` column-major vectors → ``[S, N, N]`` with ``out[s, i, j] = A(i, j)``.

    Column ``k = j·N + i`` holds ``A(i, j)`` (source *j* outer, target *i* inner),
    so a C-order reshape to ``[S, N, N]`` gives ``Aᵀ``; swap the last two axes.
    """
    S = vecs.shape[0]
    if vecs.shape[1] != n * n:
        raise GroupingError(f"expected {n * n} connection columns, got {vecs.shape[1]}")
    return np.ascontiguousarray(vecs.reshape(S, n, n).transpose(0, 2, 1))


def _matrices_to_vectors(mats: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_vectors_to_matrices`: ``[S, K, K]`` → ``[S, K²]`` column-major."""
    S, K, _ = mats.shape
    return mats.transpose(0, 2, 1).reshape(S, K * K)


# --- file parsing ----------------------------------------------------------------

def _parse_single_column(p: Path, rows: list[list[str]], rois: list[str]) -> dict[str, str]:
    labels = [row[0].strip() for row in rows]
    if len(labels) != len(rois):
        raise GroupingError(
            f"{p}: {len(labels)} group labels but the bundle has {len(rois)} ROIs "
            f"(meta.roi_names); single-column group files map to ROIs by row order, "
            f"so the counts must match exactly"
        )
    bad = [i + 1 for i, row in enumerate(rows) if len(row) != 1]
    if bad:
        raise GroupingError(f"{p}: line(s) {bad[:10]} do not have exactly one column")
    return dict(zip(rois, labels))


def _parse_by_name(p: Path, rows: list[list[str]], rois: list[str]) -> tuple[dict[str, str], int]:
    """``({roi: group} over roi_names, number of file names not in roi_names)``."""
    header = tuple(f.strip() for f in rows[0])
    if header != _BY_NAME_HEADER:
        raise GroupingError(
            f"{p}: two-column group files need the header {','.join(_BY_NAME_HEADER)!r}, "
            f"got {','.join(header)!r}"
        )
    bad = [i + 1 for i, row in enumerate(rows) if len(row) != 2]
    if bad:
        raise GroupingError(f"{p}: line(s) {bad[:10]} do not have exactly two columns")
    body = [(name.strip(), group.strip()) for name, group in rows[1:]]
    empty = [i + 2 for i, (name, group) in enumerate(body) if not name or not group]
    if empty:
        raise GroupingError(f"{p}: line(s) {empty[:10]} have an empty roi_name or group")

    names = [name for name, _ in body]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise GroupingError(f"{p}: roi_name(s) listed more than once: {dups[:10]}")
    missing = [r for r in rois if r not in set(names)]
    if missing:
        raise GroupingError(
            f"{p}: {len(missing)} bundle ROI(s) (meta.roi_names) absent from the file: "
            f"{missing[:5]}"
        )
    known = set(rois)
    roi_to_group = {name: group for name, group in body if name in known}
    return roi_to_group, len(body) - len(roi_to_group)


def _file_order(rows: list[list[str]], n_cols: int, rois: list[str]) -> list[str]:
    """ROI names in the file's row order (single-column: roi_names order)."""
    if n_cols == 1:
        return rois
    return [row[0].strip() for row in rows[1:]]


def _require_same_rois(bundle_rois: list[str], file_rois: list[str], source: str) -> None:
    missing = sorted(set(bundle_rois) - set(file_rois))
    extra = sorted(set(file_rois) - set(bundle_rois))
    if missing or extra:
        raise GroupingError(
            f"{source}: ROI names do not match the bundle's meta.roi_names — "
            f"{len(missing)} bundle ROI(s) absent from the file {missing[:5]}, "
            f"{len(extra)} file ROI(s) unknown to the bundle {extra[:5]}"
        )
