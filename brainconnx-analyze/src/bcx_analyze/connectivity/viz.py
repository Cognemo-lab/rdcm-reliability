"""Connectivity figures over interface ③ + the replayable render stage (results format §3.8).

The adapter half of visualization (generic figures live in the core): anything
that needs ROI names or the N×N matrix geometry lives here — the projection of
per-feature tables back onto the matrix (D23), the masked t-matrix, the
within-group bars, the NBS component matrix — plus :data:`FIGURES`, the registry
that says which figures apply to which analysis and what each needs from the
tables, and :func:`render_run`, which replays a results directory into a
``figures/`` folder. The generic, feature-id-keyed figures it dispatches to
(null histograms, reliability scatter, CV strip, tuning curve) are in
``bcx_analyze.core.viz``.

**Nothing is recomputed and the input bundle is never opened.** Every figure is
drawn from the ③ tables and manifest alone: ``feature_meta`` (``roi_source`` /
``roi_target`` / ``is_diagonal``) is echoed into every table for exactly this,
and node order is ``manifest["source_bundles"][<first folder>]["roi_names"]``.

**Matrix orientation (load-bearing).** The bundle convention is ``A(i, j)`` =
connection from *source* ROI ``j`` to *target* ROI ``i`` (interface ① §1.3), so
a directed feature ``src->tgt`` lands at ``[row = tgt, col = src]``: rows are
targets, columns are sources — the same orientation as the matrices pipeline 1
writes. A pair feature ``a<>b`` (``a`` before ``b`` in ``roi_names``) fills the
**upper triangle** ``[a, b]`` and is mirrored by block: the symmetric block
``ec_sym`` is *copied* into the lower triangle; the antisymmetric block
``ec_asym`` (``a<>b`` = ``EC[a->b] − EC[b->a]``, D15) is drawn as the full
**antisymmetric matrix in the directed orientation**: its value lands at
``[row = b, col = a]`` — the cell that, read as ``[target, source]``, *is* the
``a->b`` connection — and ``−value`` at ``[row = a, col = b]``, so
``M[b, a] = −M[a, b]`` and every cell reads like the directed one — red at
``[target row, source column]`` = the source→target direction gained relative
dominance in the second condition (folder 1). (Placing ``+value`` at ``[a, b]`` would put
the ``a->b`` gain in the ``b->a`` cell — the opposite reading to ``ec_offdiag``.) A
pair block with *no* mirror (none is declared today) is re-oriented when the
matrix is *displayed* in another order (``order="group"``): each pair stays in
the upper triangle of what is drawn, sign flipped if the pair was reversed, so
"positive ⇒ row → column stronger" holds in every ordering. A within feature
``G->G`` fills the diagonal.

**What an asymmetry cell cannot say.** An ``ec_asym`` contrast is a difference
of differences — ``(EC[a->b] − EC[b->a])`` in the second folder minus the same in the first —
so a red cell only says ``a->b`` gained *relative* dominance; whether ``a->b``
rose, ``b->a`` fell, or both is invisible in any triangle convention. The
``direction_pairs`` figure (:func:`plot_direction_pairs`) answers it by drawing
the two *directed* contrasts of each significant pair from the ``ec_offdiag``
table of the same run, side by side with their CIs.

**PLSC.** A ``plsc`` artifact's ``saliences_`` table is long (one row
per feature per LV); :func:`plsc_lv_table` takes one LV as a per-feature table so
the same matrix machinery draws the LV1 bootstrap ratios (``bsr_matrix``, cells
with ``|BSR|`` below the ``bsr_threshold`` render option greyed). The
deduplicated ``fc`` block is drawn as a symmetric pair block (both triangles).
Diagonal blocks (``ec_self``, ``*_within``) are bars per ROI / group
(:func:`plot_bsr_bars`), not a matrix diagonal.

**Cross-validated regression.** A ``regression_cv`` artifact's ``features_`` table
is long too (one row per feature per outcome); :func:`cv_outcome_table` takes one
outcome. Its pattern figures — the Haufe pattern, opacity = selection frequency —
are descriptive (no p values) and drawn once per outcome. Its features are derived
by the caller, so the manifest has no source bundle: the ROIs and their order come
from the features' own ``feature_meta`` (:func:`cv_roi_names`), and features without
ROI geometry (:func:`has_roi_geometry`) get no pattern figure.

**Self-connection blocks are bars, never matrices (D32).** Every diagonal
("within"-kind) block — ``ec_self`` (one bar per ROI), ``ec_self_group`` (one
per group) and the D13 ``*_within`` blocks — is drawn as bars in every analysis
that offers per-feature figures: ``within_bars`` (mass-univariate),
``coef_bars`` (classification: fold-mean coefficient, opacity = selection
frequency, grey = never selected — the D30 (6) states) and ``bsr_bars`` (PLSC).
The matrix figures are restricted to directed / pair blocks. Above 40 bars the
bars are vertical with no tick labels and, given a grouping, ordered by group
with a group colour strip beneath (D30 (4)) — all ROIs drawn, not a top-N, so
the read stays at the group level.

**Headless.** Built with ``matplotlib.figure.Figure`` directly, no ``pyplot``.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from bcx_analyze.connectivity.features import PAIR_SEP, SELF_BLOCKS, SEP
from bcx_analyze.connectivity.grouping import RoiGrouping, load_roi_groups
from bcx_analyze.core.results import (
    CLASSIFICATION_ANALYSIS,
    CVREGRESSION_ANALYSIS,
    NBS_ANALYSIS,
    PLSC_ANALYSIS,
    REGRESSION_ANALYSIS,
    TUNING_ANALYSIS,
    Results,
    read_results,
)
from bcx_analyze.core.viz import (
    SIGNIFICANCE_ALPHA,
    THRESHOLD_COLOUR,
    TIER_COLOURS,
    PairedRow,
    VizError,
    manifest_float,
    plot_cv_folds,
    plot_cv_r2,
    plot_design_scores,
    plot_paired_contrasts,
    plot_null_histogram,
    plot_null_histograms,
    plot_predicted_observed,
    plot_reliability_effect,
    plot_tuning_curve,
    significance_tier,
)

MASSUNIV_ANALYSIS = "mass_univariate_2group"

MAX_LABELLED_ROIS = 40          # tick labels shown at N ≤ 40; above that the group strip carries identity
MAX_GROUPS = 20                 # tab10 for K ≤ 10, tab20 for K ≤ 20; more is unreadable
DIVERGING_CMAP = "RdBu_r"       # blue negative, white zero, red positive
MASKED_COLOUR = "#d9d9d9"       # non-significant cells under a mask
NAN_MARK_COLOUR = "#555555"     # the "×" marking a NaN bar (bsr_bars)
PAIRED_CEILING_NOTE = ("paired d (mean diff / SD of diffs): the sqrt(ICC) ceiling bounds\n"
                       "effects scaled by the between-subject SD; here it is descriptive")
SYMMETRIC_PAIR_BLOCKS = ("ec_sym",)        # pair blocks whose value is orientation-free (mirror = "copy")
ANTISYMMETRIC_PAIR_BLOCKS = ("ec_asym",)   # pair blocks whose value flips sign with orientation (mirror = "sign")
MIRROR_MODES = (None, "copy", "sign")       # how a pair a<>b fills [b, a]: not at all / same value / negated
DIRECTION_PAIRS_TOP_N = 25                 # rows in direction_pairs for an ROI-level run (grouped runs: all)
MAX_LABEL_CHARS = 30                       # ROI names longer than this are truncated with an ellipsis
MASKS = (None, "fdr", "fwer")
MASK_COLUMN = {"fdr": "p_fdr", "fwer": "p_perm_fwer"}
ORDERS = ("file", "group")
DEFAULT_BSR_THRESHOLD = 2.58               # |BSR| ≈ z for p < .01; published PLSC often uses a stricter cut
PLSC_SYMMETRIC_BLOCKS = ("fc",)            # PLSC folds these to one a<>b column per pair (plsc_run.DEDUPE_BLOCKS)
REGRESSION_SYMMETRIC_BLOCKS = ("fc",)      # continuous regression folds these too (regress_run.DEDUPE_BLOCKS)
MAX_NULL_PANELS = 4                        # null_singular_value draws at most this many LVs
CV_PATTERN_NOTE = "descriptive — no p values"   # every regression_cv pattern figure says so


# --- 5. features → matrix ------------------------------------------------------

def block_kind(table: pd.DataFrame) -> str:
    """``'directed'`` (``src->tgt``), ``'pair'`` (``a<>b``) or ``'within'`` (``G->G``) from a feature table.

    Uses the id convention (``PAIR_SEP`` marks a pair) and ``is_diagonal`` (or
    ``roi_source == roi_target`` when the table lacks the column, as the NBS
    ``edges_`` table does). A table mixing kinds is refused.
    """
    _require(table, ("roi_source", "roi_target"), "block_kind")
    ids = table.index.astype(str)
    is_pair = np.array([PAIR_SEP in i for i in ids])
    if "is_diagonal" in table.columns:
        is_diag = table["is_diagonal"].to_numpy(dtype=bool)
    else:
        is_diag = (table["roi_source"] == table["roi_target"]).to_numpy()
    kinds = set()
    if is_pair.any():
        kinds.add("pair")
    if (is_diag & ~is_pair).any():
        kinds.add("within")
    if (~is_diag & ~is_pair).any():
        kinds.add("directed")
    if len(kinds) != 1:
        raise VizError(f"block_kind: table mixes feature kinds {sorted(kinds)} "
                       f"(pair ids contain {PAIR_SEP!r}; within ids have is_diagonal)")
    return kinds.pop()


def pair_mirror(block: str) -> str | None:
    """The mirror mode a block's pairs are drawn with: ``"copy"`` (``ec_sym``), ``"sign"`` (``ec_asym``), else None."""
    if block in SYMMETRIC_PAIR_BLOCKS:
        return "copy"
    if block in ANTISYMMETRIC_PAIR_BLOCKS:
        return "sign"
    return None


def _mirror_mode(mirror_pairs) -> str | None:
    """Normalise ``mirror_pairs``: ``False``/``None`` → None, ``True`` → ``"copy"``, else one of :data:`MIRROR_MODES`."""
    if mirror_pairs is True:
        return "copy"
    if mirror_pairs is False:
        return None
    if mirror_pairs not in MIRROR_MODES:
        raise VizError(f"mirror_pairs must be one of {MIRROR_MODES} (or a bool), got {mirror_pairs!r}")
    return mirror_pairs


def matrix_from_features(features: pd.DataFrame, roi_names: Sequence[str], value: str,
                         *, mirror_pairs: bool | str | None = None,
                         display_order: Sequence[str] | None = None,
                         signed: bool = True) -> np.ndarray:
    """Project the column ``value`` of a feature table onto an N×N matrix (NaN elsewhere).

    ``roi_names`` is the node order (the manifest's ``roi_names``; for a grouped
    artifact these are the group names). Placement by feature kind:

    - directed ``src->tgt`` → ``M[tgt, src]`` (rows = targets, columns = sources:
      the bundle's ``A(i, j)`` = source *j* → target *i*);
    - pair ``a<>b`` → ``M[a, b]`` with ``a`` before ``b`` in ``roi_names`` (upper
      triangle), plus ``M[b, a]`` by ``mirror_pairs``: ``"copy"`` (or ``True``)
      writes the same value to both cells (``ec_sym``); ``"sign"`` draws the
      antisymmetric matrix in the *directed* orientation — ``value`` at
      ``M[b, a]`` (the ``[target, source]`` cell of ``a->b``, whose gain a
      positive ``a<>b`` means) and ``−value`` at ``M[a, b]`` when ``signed``, the
      same value in both when not (a mask or an opacity is orientation-free);
      ``None`` (or ``False``) leaves the lower triangle empty. Use
      :func:`pair_mirror` to pick the mode for a block by name;
    - within ``G->G`` → ``M[G, G]``.

    **``display_order``** (non-mirrored pairs only): the ROI order the matrix will be *shown*
    in (a permutation of ``roi_names``, e.g. groups made contiguous). Each pair
    is then placed so that the ROI *earlier in the display order* is the row —
    i.e. the pair sits in the upper triangle of the displayed matrix — and when
    that reverses the pair (``b`` shown before ``a``) a ``signed`` value is
    negated, so the reading rule is always "positive ⇒ row → column is the
    stronger direction". Pass ``signed=False`` for orientation-free columns
    (a mask, ``selection_frequency``). Without ``display_order`` the placement is
    ``roi_names`` order (the atlas order), which is only upper-triangular when
    the matrix is shown in that same order.

    A ``roi_source`` / ``roi_target`` absent from ``roi_names``, a pair whose
    ``roi_source`` comes after its ``roi_target``, or two features landing in
    the same cell are hard errors naming the offender.
    """
    _require(features, ("roi_source", "roi_target", value), "matrix_from_features")
    mirror = _mirror_mode(mirror_pairs)
    names = list(roi_names)
    if len(set(names)) != len(names):
        raise VizError("matrix_from_features: roi_names has duplicates")
    pos = {r: k for k, r in enumerate(names)}
    rank = None
    if display_order is not None:
        disp = list(display_order)
        if sorted(disp) != sorted(names):
            raise VizError("matrix_from_features: display_order must be a permutation of roi_names")
        rank = {r: k for k, r in enumerate(disp)}
    kind = block_kind(features)
    N = len(names)
    M = np.full((N, N), np.nan)
    filled = np.zeros((N, N), dtype=bool)

    unknown = sorted({r for col in ("roi_source", "roi_target")
                      for r in features[col].astype(str) if r not in pos})
    if unknown:
        raise VizError(f"matrix_from_features: {len(unknown)} ROI name(s) in the table are not "
                       f"in roi_names: {unknown[:5]} (roi_names has {N} entries)")

    vals = features[value].to_numpy(dtype=float)
    src = features["roi_source"].astype(str).to_numpy()
    tgt = features["roi_target"].astype(str).to_numpy()
    for fid, s, t, v in zip(features.index.astype(str), src, tgt, vals):
        i, j = pos[s], pos[t]
        if kind == "directed":
            cells = [(j, i)]                       # [target, source]
        elif kind == "within":
            if i != j:
                raise VizError(f"matrix_from_features: within feature {fid!r} has "
                               f"roi_source != roi_target")
            cells = [(i, i)]
        else:                                      # pair
            if i >= j:
                raise VizError(f"matrix_from_features: pair {fid!r} has roi_source {s!r} at or "
                               f"after roi_target {t!r} in roi_names; pairs are a<>b with a first")
            if mirror == "copy":
                cells = [(i, j), (j, i)]
            elif mirror == "sign":
                # a<>b = EC[a->b] − EC[b->a] belongs, in the directed [target, source]
                # orientation, at [b, a]; its negation at [a, b]
                cells = [(j, i), (i, j)]
            elif rank is not None and rank[s] > rank[t]:
                cells = [(j, i)]                   # b is shown first: row b, col a, sign flipped
                if signed:
                    v = -v
            else:
                cells = [(i, j)]
        for n_cell, (r, c) in enumerate(cells):
            if filled[r, c]:
                raise VizError(f"matrix_from_features: feature {fid!r} lands on an already-filled "
                               f"cell [{names[r]!r}, {names[c]!r}]")
            # the second cell of an antisymmetric pair ([a, b]) carries the negated value
            M[r, c] = -v if (mirror == "sign" and signed and n_cell == 1) else v
            filled[r, c] = True
    return M


def significance_mask(features: pd.DataFrame, mask: str | None,
                      alpha: float = SIGNIFICANCE_ALPHA) -> pd.Series:
    """Boolean Series, True where a feature is **shown** under ``mask`` (None → all True).

    ``'fdr'`` keeps ``p_fdr < alpha``; ``'fwer'`` keeps ``p_perm_fwer < alpha``.
    A NaN p is never shown.
    """
    if mask not in MASKS:
        raise VizError(f"mask must be one of {MASKS}, got {mask!r}")
    if mask is None:
        return pd.Series(True, index=features.index, name="shown")
    col = MASK_COLUMN[mask]
    _require(features, (col,), f"significance_mask({mask!r})")
    return pd.Series(features[col].to_numpy(dtype=float) < alpha, index=features.index, name="shown")


def group_order(roi_names: Sequence[str], grouping: RoiGrouping) -> np.ndarray:
    """Permutation of ``range(N)`` that makes groups contiguous (stable within a group).

    Groups appear in ``grouping.group_names`` order; ROIs keep their file order
    inside each group. ``roi_names`` must be exactly the grouping's ROIs.
    """
    names = list(roi_names)
    grouping.membership(names)                       # raises on a mismatch
    rank = {g: k for k, g in enumerate(grouping.group_names)}
    keys = np.array([rank[grouping.roi_to_group[r]] for r in names])
    return np.argsort(keys, kind="stable")


# --- 6. the matrix figure ------------------------------------------------------

def plot_matrix(features: pd.DataFrame, roi_names: Sequence[str], *, value: str = "t",
                mask: str | None = None, grouping: RoiGrouping | None = None,
                order: str = "file", title: str | None = None,
                alpha_column: str | None = None, mirror_pairs: bool | str | None = None,
                alpha: float = SIGNIFICANCE_ALPHA, value_label: str | None = None,
                shown: pd.Series | None = None, shown_label: str | None = None,
                grey_nan: bool = False) -> Figure:
    """``imshow`` of a feature column projected onto the matrix, diverging colours about zero.

    - ``value``: the column drawn (``t`` for a mass-univariate block, ``mean_coef``
      for a classification block); the colour range is symmetric, ±max|value|.
    - ``mask``: ``None`` / ``'fdr'`` / ``'fwer'`` — cells whose feature is *not*
      significant (``p_fdr`` / ``p_perm_fwer`` ≥ 0.05) are greyed out; cells with
      no feature (e.g. the diagonal of an off-diagonal block) stay white.
    - ``alpha_column``: per-cell opacity from a 0–1 column (classification:
      ``selection_frequency``, so a coefficient seen in every fold is solid and a
      rarely-selected one faint); a feature with opacity **0** (never selected)
      is drawn in the mask grey, so white always means "no feature here".
      Not combined with ``mask``.
    - ``grouping`` / ``order``: with a :class:`RoiGrouping` a colour strip along
      both axes shows each ROI's group (legend of group names; ``tab10`` for
      K ≤ 10, ``tab20`` for K ≤ 20, more refused) and ``order="group"`` permutes
      rows and columns so groups are contiguous, with thin separators. ROI tick
      labels are shown only when N ≤ 40. A grouped artifact (ROIs = groups)
      needs no grouping.
    - ``mirror_pairs``: ``"copy"`` for ``ec_sym``, ``"sign"`` for ``ec_asym`` (the
      antisymmetric matrix in the directed orientation: both triangles,
      ``a<>b`` at ``[b, a]`` and its negation at ``[a, b]``, masks and opacity
      mirrored unchanged — every cell then reads like a directed one: red at
      [target row, source column] = source→target gained relative dominance),
      ``None`` for a pair block that is to stay upper-only; see
      :func:`matrix_from_features` and :func:`pair_mirror`. A non-mirrored pair
      block is oriented by the *displayed* order (upper triangle, sign flipped
      where a pair was reversed by ``order="group"``), so "+ = row → column
      stronger" holds in every ordering.
    - ``value_label``: colourbar / subtitle text when ``value`` is a scratch column.
    - ``shown`` / ``shown_label``: an explicit per-feature boolean mask (indexed
      like ``features``; False → grey) for a rule the ``p``-column masks do not
      cover — PLSC's ``|BSR| ≥ threshold``; ``shown_label`` names the rule in the
      subtitle. Not combined with ``mask`` or ``alpha_column``.
    - ``grey_nan``: a feature in the table whose ``value`` is NaN is drawn in the
      mask grey (present, no value), not white, which stays "no feature" (D30);
      PLSC's bsr_matrix sets it for a NaN BSR (boot SE NaN or 0, e.g.
      ``n_bootstraps=0``). The subtitle counts such features.

    Rows are targets, columns sources (module docstring). Returns a figure whose
    first axes is the matrix; strip axes are labelled ``group_strip_rows`` /
    ``group_strip_cols`` (``Axes.get_label``) so they can be found.
    """
    if order not in ORDERS:
        raise VizError(f"order must be one of {ORDERS}, got {order!r}")
    if mask is not None and alpha_column is not None:
        raise VizError("plot_matrix: mask and alpha_column cannot be combined")
    if shown is not None and (mask is not None or alpha_column is not None):
        raise VizError("plot_matrix: shown cannot be combined with mask or alpha_column")
    if shown is not None:
        shown = shown.reindex(features.index)
        if shown.isna().any():
            raise VizError("plot_matrix: shown must cover every feature in the table")
        show_series = shown.astype(bool)
    else:
        show_series = significance_mask(features, mask, alpha)
    if order == "group" and grouping is None:
        raise VizError("plot_matrix: order='group' needs a grouping")
    mirror = _mirror_mode(mirror_pairs)
    names = list(roi_names)
    N = len(names)
    perm = np.arange(N)
    if grouping is not None:
        _check_groups(grouping)
        if order == "group":
            perm = group_order(names, grouping)
    names_p = [names[k] for k in perm]

    # Pairs are oriented by the DISPLAYED order (upper triangle of what is drawn,
    # sign flipped where the pair was reversed) — the reading rule is then
    # "positive ⇒ row → column stronger" whatever the ordering.
    M = matrix_from_features(features, names, value, mirror_pairs=mirror,
                             display_order=names_p, signed=True)
    shown_m = matrix_from_features(features.assign(_shown=show_series.astype(float)),
                                   names, "_shown", mirror_pairs=mirror,
                                   display_order=names_p, signed=False) > 0.5
    opacity = None
    if alpha_column is not None:
        opacity = matrix_from_features(features, names, alpha_column, mirror_pairs=mirror,
                                       display_order=names_p, signed=False)
        if np.nanmin(opacity) < 0 or np.nanmax(opacity) > 1:
            raise VizError(f"plot_matrix: alpha_column {alpha_column!r} must lie in [0, 1]")

    present = None
    if grey_nan:
        present = matrix_from_features(features.assign(_present=1.0), names, "_present", mirror_pairs=mirror,
                                       display_order=names_p, signed=False) > 0.5

    M, shown_m = M[np.ix_(perm, perm)], shown_m[np.ix_(perm, perm)]
    if opacity is not None:
        opacity = opacity[np.ix_(perm, perm)]
    if present is not None:
        present = present[np.ix_(perm, perm)]

    rgba, norm, cmap = _rgba_image(M, shown_m, opacity, present)
    fig, ax = _matrix_axes(N, grouping is not None)
    ax.imshow(rgba, interpolation="nearest", aspect="equal")
    kind = block_kind(features)
    if kind == "pair" and mirror == "copy":
        xlabel, ylabel = "ROI b", "ROI a"
    elif kind == "pair" and mirror is None:
        xlabel, ylabel = "ROI b (column)", "ROI a (row)"
    else:                                              # directed, within, antisymmetric pair
        xlabel, ylabel = "source ROI", "target ROI"
    _decorate_matrix(fig, ax, names_p, grouping, perm, xlabel=xlabel, ylabel=ylabel)
    label = value_label or value
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.046, pad=0.04, label=label)
    # count features, not cells (a mirrored pair block draws every feature twice)
    n_shown = int((show_series.to_numpy() & np.isfinite(features[value].to_numpy(dtype=float))).sum())
    sub = label + (f", {mask.upper()} < {alpha:g}: {n_shown} of {len(features)} shown" if mask else "")
    if shown is not None:
        sub += f", {shown_label or 'shown'}: {n_shown} of {len(features)} shown"
    n_nan = int((~np.isfinite(features[value].to_numpy(dtype=float))).sum())
    if grey_nan and n_nan:
        sub += f", {n_nan} NaN (grey)"
    if alpha_column:
        sub += f", opacity = {alpha_column} (grey = never selected)"
    if kind == "pair" and mirror is None:
        sub += "\nunordered pairs, upper triangle: + = row ROI -> column ROI is the stronger direction (D15)"
    elif kind == "pair" and mirror == "sign":
        sub += ("\nantisymmetric matrix (D15), read like ec_offdiag:"
                "\nred at [target row, source column] = source→target gained"
                "\nrelative dominance in the second condition")
    ax.set_title((title + "\n" if title else "") + sub, fontsize=10)
    return fig


# --- 7. bars for diagonal blocks (within-group, self-connections) -----------------

POSITIVE_COLOUR = "#b2182b"     # RdBu_r ends: red = positive, blue = negative
NEGATIVE_COLOUR = "#2166ac"


def _bar_order(present: Sequence[str], roi_names: Sequence[str] | None,
               grouping: RoiGrouping | None, order: str) -> list[str]:
    """Bar order: ``roi_names`` order (or table order without it), then by group under ``order="group"``."""
    if order not in ORDERS:
        raise VizError(f"order must be one of {ORDERS}, got {order!r}")
    if order == "group" and grouping is None:
        raise VizError("bars: order='group' needs a grouping")
    have = set(present)
    names = [r for r in roi_names if r in have] if roi_names is not None else list(present)
    if grouping is not None:
        _check_groups(grouping)
        if order == "group":
            rank = {g: k for k, g in enumerate(grouping.group_names)}
            names = sorted(names, key=lambda r: rank[grouping.roi_to_group[r]])   # stable
    return names


def _vertical_bars(names: list[str], vals: np.ndarray, colours, *, grouping: RoiGrouping | None,
                   order: str, ylabel: str, err: np.ndarray | None = None):
    """One vertical bar per ROI / group; tick labels up to 40 bars, else a group strip (with a grouping).

    ``colours`` are RGBA per bar (an alpha < 1 is how ``coef_bars`` draws
    selection frequency). ``err`` is a ``[2, n]`` lower / upper error. Returns
    ``(fig, ax)``; the strip axes is labelled ``group_strip_cols``.
    """
    n = len(names)
    strip = grouping is not None and n > MAX_LABELLED_ROIS
    fig = Figure(figsize=(float(np.clip(0.09 * n + 3, 6, 16)), 4.6), constrained_layout=True)
    if strip:
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.06], hspace=0.02)
        ax = fig.add_subplot(gs[0])
        sax = fig.add_subplot(gs[1], sharex=ax, label="group_strip_cols")
    else:
        ax = fig.add_subplot()
    x = np.arange(n)
    ax.bar(x, np.nan_to_num(vals), color=colours, edgecolor="none", width=0.85)
    if err is not None:
        ax.errorbar(x, vals, yerr=err, fmt="none", ecolor="#000000", elinewidth=0.8, capsize=2)
    ax.axhline(0, color="#000000", linewidth=0.8)
    ax.set_ylabel(ylabel)
    if n <= MAX_LABELLED_ROIS:
        ax.set_xticks(x, [truncate_label(r) for r in names], rotation=90, fontsize=7)
    else:
        ax.set_xticks([])
    ax.set_xlim(-0.6, n - 0.4)
    if strip:
        palette = group_palette(grouping)
        idx = np.array([grouping.group_names.index(grouping.roi_to_group[r]) for r in names])
        listed = mcolors.ListedColormap([palette[g] for g in grouping.group_names])
        sax.imshow(idx[None, :], cmap=listed, vmin=0, vmax=grouping.K - 1, aspect="auto",
                   interpolation="nearest", extent=(-0.5, n - 0.5, 0, 1))
        sax.set_yticks([])
        sax.set_xlabel("ROI (grouped)" if order == "group" else "ROI (file order)")
        if order == "group":                         # thin separators between contiguous groups
            for k in np.flatnonzero(idx[1:] != idx[:-1]):
                ax.axvline(k + 0.5, color="#000000", linewidth=0.4, alpha=0.4)
        handles = [Patch(color=palette[g], label=f"{g} ({grouping.sizes[g]})") for g in grouping.group_names]
        fig.legend(handles=handles, loc="outside right upper", fontsize=8, frameon=False, title="ROI group")
    return fig, ax


def _tier_legend(ax, alpha: float) -> None:
    handles = [Patch(color=TIER_COLOURS["fwer"], label=f"** FWER < {alpha:g}"),
               Patch(color=TIER_COLOURS["fdr"], label=f"* FDR < {alpha:g}"),
               Patch(color=TIER_COLOURS["none"], label="not significant")]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="best")


def plot_within_bars(features: pd.DataFrame, *, value: str = "cohens_d",
                     title: str | None = None, alpha: float = SIGNIFICANCE_ALPHA,
                     roi_names: Sequence[str] | None = None, grouping: RoiGrouping | None = None,
                     order: str = "file", fdr_column: str = "p_fdr",
                     value_label: str | None = None) -> Figure:
    """Bars per ROI / group for a diagonal block: ``*_within``, ``ec_self``, ``ec_self_group``.

    ``value="cohens_d"`` (default) or ``"t"`` draws the bar alone; ``"mean_diff"``
    adds the 95% CI from ``mean_diff_ci_low`` / ``mean_diff_ci_high``. Bars are
    coloured by significance tier; FDR / FWER survivors are also marked ``*`` /
    ``**``. Zero line drawn. Up to 40 bars: horizontal, one labelled row each
    (one axes). Above 40 (ROI-level ``ec_self``): vertical bars, no labels and,
    with a ``grouping``, a group colour strip beneath — ``order="group"`` makes
    the groups contiguous. ``roi_names`` sets the bar order (default: table order).
    ``fdr_column`` names the FDR tier column (``p_perm_fdr`` for a continuous regression
    artifact) and ``value_label`` the axis label (default: the 2-group reading).
    """
    _require(features, ("roi_source", value, fdr_column, "p_perm_fwer"), "plot_within_bars")
    if block_kind(features) != "within":
        raise VizError("plot_within_bars: not a within block (features are not all diagonal)")
    by_roi = features.set_index(features["roi_source"].astype(str))
    groups = _bar_order(by_roi.index.tolist(), roi_names, grouping, order)
    by_roi = by_roi.loc[groups]
    vals = by_roi[value].to_numpy(dtype=float)
    tier = significance_tier(by_roi, alpha, fdr_column=fdr_column).to_numpy()
    colours = [TIER_COLOURS[t] for t in tier]
    err = None
    if value == "mean_diff":
        _require(features, ("mean_diff_ci_low", "mean_diff_ci_high"), "plot_within_bars(mean_diff)")
        lo = by_roi["mean_diff_ci_low"].to_numpy(dtype=float)
        hi = by_roi["mean_diff_ci_high"].to_numpy(dtype=float)
        err = np.vstack([vals - lo, hi - vals])
    xlabel = value_label or f"{value} (second − first folder)"
    default_title = "Within-group mean edge"          # render_run passes a block-specific title

    if len(groups) > MAX_LABELLED_ROIS:
        fig, ax = _vertical_bars(groups, vals, colours, grouping=grouping, order=order,
                                 ylabel=xlabel, err=err)
        _tier_legend(ax, alpha)
        n_sig = int((tier != "none").sum())
        ax.set_title((title or default_title) + f"\nFDR / FWER < {alpha:g}: {n_sig} of {len(groups)}",
                     fontsize=10)
        return fig

    fig = Figure(figsize=(6, 0.45 * max(len(groups), 4) + 1.2), constrained_layout=True)
    ax = fig.add_subplot()
    y = np.arange(len(groups))
    ax.barh(y, np.nan_to_num(vals), color=colours, edgecolor="none")
    if err is not None:
        ax.errorbar(vals, y, xerr=err, fmt="none", ecolor="#000000", elinewidth=1, capsize=3)
    span = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1.0
    for k, (v, t) in enumerate(zip(vals, tier)):
        if not np.isfinite(v):
            ax.text(0, k, "NaN", va="center", ha="center", fontsize=8, color="#555555")
            continue
        star = {"fwer": "**", "fdr": "*", "none": ""}[t]
        if star:
            ax.text(v + np.sign(v) * 0.03 * span, k, star, va="center",
                    ha="left" if v >= 0 else "right", fontsize=11)
    ax.axvline(0, color="#000000", linewidth=0.8)
    ax.set_yticks(y, groups)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    _tier_legend(ax, alpha)
    ax.set_title(title or default_title)
    return fig


def plot_coef_bars(features: pd.DataFrame, *, roi_names: Sequence[str] | None = None,
                   grouping: RoiGrouping | None = None, order: str = "file",
                   title: str | None = None, value: str = "mean_coef",
                   value_label: str = "mean coefficient (fold mean)",
                   sign_note: str = "+ = pushes the prediction towards the second condition") -> Figure:
    """Classification importances of a diagonal block as bars (D32: never a matrix).

    One bar per ROI / group: height = fold-mean coefficient ``mean_coef``, red /
    blue by sign, **opacity = ``selection_frequency``** (a coefficient seen in one
    fold is faint) and a feature **never selected** (frequency 0, or a NaN
    ``mean_coef``) drawn as a grey tick at zero — the D30 (6) states, as in
    ``coef_matrix``. Ordering / strip rules as :func:`plot_within_bars`'s
    vertical layout (tick labels up to 40 bars). ``value`` / ``value_label`` /
    ``sign_note`` draw another per-feature column the same way (the cross-validated
    regression's ``haufe_pattern``).
    """
    _require(features, ("roi_source", value, "selection_frequency"), "plot_coef_bars")
    if block_kind(features) != "within":
        raise VizError("plot_coef_bars: not a diagonal block (features are not all src == tgt)")
    by_roi = features.set_index(features["roi_source"].astype(str))
    names = _bar_order(by_roi.index.tolist(), roi_names, grouping, order)
    by_roi = by_roi.loc[names]
    coef = by_roi[value].to_numpy(dtype=float)
    freq = by_roi["selection_frequency"].to_numpy(dtype=float)
    if np.nanmin(freq) < 0 or np.nanmax(freq) > 1:
        raise VizError("plot_coef_bars: selection_frequency must lie in [0, 1]")
    never = ~np.isfinite(coef) | ~(np.nan_to_num(freq) > 0)
    grey = mcolors.to_rgba(MASKED_COLOUR)
    colours = []
    for c, f, nv in zip(coef, freq, never):
        if nv:
            colours.append(grey)
        else:
            colours.append(mcolors.to_rgba(POSITIVE_COLOUR if c > 0 else NEGATIVE_COLOUR, alpha=float(f)))
    vals = np.where(never, 0.0, coef)
    fig, ax = _vertical_bars(names, vals, colours, grouping=grouping, order=order, ylabel=value_label)
    if never.any():
        ax.scatter(np.flatnonzero(never), np.zeros(int(never.sum())), marker="|", s=60,
                   color=MASKED_COLOUR, zorder=3)
    n_sel = int((~never).sum())
    sub = f"opacity = selection_frequency; grey = never selected ({n_sel} of {len(names)} selected)\n{sign_note}"
    ax.set_title((title + "\n" if title else "") + sub, fontsize=10)
    return fig


# --- 8. NBS component ----------------------------------------------------------

def plot_nbs_component(edges: pd.DataFrame, components: pd.DataFrame, roi_names: Sequence[str],
                       *, component_id: int = 0, grouping: RoiGrouping | None = None,
                       order: str = "file", title: str | None = None,
                       mirror_pairs: bool | str | None = None) -> Figure:
    """The component's adjacency as a matrix: its suprathreshold edges coloured by signed ``t``.

    Everything outside the component is blank. The title carries the component's
    ``extent``, ``n_nodes`` and ``p_fwer`` (from ``components_``). Same
    label / strip / order rules as :func:`plot_matrix`. An empty components
    table returns a figure stating that no component was found; a
    ``component_id`` absent from a non-empty table is an error.
    """
    _require(edges, ("roi_source", "roi_target", "t", "suprathreshold", "component_id"),
             "plot_nbs_component")
    _require(components, ("component_id", "extent", "n_nodes", "p_fwer"), "plot_nbs_component")
    if components.empty:
        fig = Figure(figsize=(6, 4), constrained_layout=True)
        ax = fig.add_subplot()
        ax.set_axis_off()
        ax.text(0.5, 0.5, "no suprathreshold edge → no NBS component", ha="center",
                va="center", fontsize=11, transform=ax.transAxes)
        ax.set_title(title or "NBS component")
        return fig
    row = components[components["component_id"] == component_id]
    if row.empty:
        raise VizError(f"plot_nbs_component: component_id {component_id} not in components "
                       f"(have {components['component_id'].tolist()})")
    row = row.iloc[0]
    in_comp = (edges["component_id"] == component_id) & edges["suprathreshold"].astype(bool)
    sub = edges.assign(_t=np.where(in_comp, edges["t"].to_numpy(dtype=float), np.nan))
    head = (f"component {component_id}: extent {row['extent']:g}, {int(row['n_nodes'])} nodes, "
            f"p_fwer = {row['p_fwer']:.3g}")
    return plot_matrix(sub, roi_names, value="_t", grouping=grouping, order=order,
                       title=(title + "\n" if title else "") + head, mirror_pairs=mirror_pairs,
                       value_label="t (suprathreshold edges of the component)")


# --- 9. direction pairs: the two directed contrasts behind each asymmetry --------

def truncate_label(name: str, max_chars: int = MAX_LABEL_CHARS) -> str:
    """``name`` cut to ``max_chars`` with a trailing ellipsis when longer."""
    name = str(name)
    return name if len(name) <= max_chars else name[:max_chars - 1] + "…"


def direction_pair_rows(asym: pd.DataFrame, offdiag: pd.DataFrame, *, n_top: int | None = DIRECTION_PAIRS_TOP_N,
                        alpha: float = SIGNIFICANCE_ALPHA) -> tuple[list[PairedRow], list[str], bool]:
    """Assemble the ``direction_pairs`` rows from a run's ``ec_asym`` and ``ec_offdiag`` tables.

    Selects the pairs with ``p_fdr < alpha`` in ``asym``, sorted by ``|t|``
    descending, and keeps the first ``n_top`` (``None`` = all). When no pair is
    FDR-significant it falls back to the top ``n_top`` by ``|t|`` overall and
    the third return value is True (the caller says so in the title). For each
    pair ``a<>b`` the two directed features ``a->b`` and ``b->a`` are looked up in
    ``offdiag`` by ``roi_source`` / ``roi_target``; a missing one is a hard
    error naming the pair. Returns ``(rows, pair_ids, fell_back)``; each row's
    first series is ``a->b``, its second ``b->a``, its tier the pair's own
    (from ``asym``).
    """
    _require(asym, ("roi_source", "roi_target", "t", "p_fdr", "p_perm_fwer"), "direction_pairs(asym)")
    _require(offdiag, ("roi_source", "roi_target", "mean_diff", "mean_diff_ci_low", "mean_diff_ci_high"),
             "direction_pairs(offdiag)")
    if block_kind(asym) != "pair":
        raise VizError("direction_pairs: the asymmetry table is not a pair block (ids are not a<>b)")
    if block_kind(offdiag) != "directed":
        raise VizError("direction_pairs: the directed table is not a directed block (ids are not src->tgt)")
    if n_top is not None and n_top < 1:
        raise VizError(f"direction_pairs: n_top must be ≥ 1 or None, got {n_top}")
    tier = significance_tier(asym, alpha)
    abs_t = asym["t"].abs()
    sig = asym["p_fdr"].to_numpy(dtype=float) < alpha
    fell_back = not sig.any()
    cand = asym if fell_back else asym[sig]
    chosen = cand.assign(_abs_t=abs_t[cand.index]).sort_values("_abs_t", ascending=False, kind="stable")
    if n_top is not None:
        chosen = chosen.iloc[:n_top]

    src = offdiag["roi_source"].astype(str).to_numpy()
    tgt = offdiag["roi_target"].astype(str).to_numpy()
    directed = {(s_, t_): k for k, (s_, t_) in enumerate(zip(src, tgt))}
    md = offdiag["mean_diff"].to_numpy(dtype=float)
    lo = offdiag["mean_diff_ci_low"].to_numpy(dtype=float)
    hi = offdiag["mean_diff_ci_high"].to_numpy(dtype=float)

    rows, ids = [], []
    for fid, a, b in zip(chosen.index.astype(str), chosen["roi_source"].astype(str),
                         chosen["roi_target"].astype(str)):
        missing = [f"{x}{SEP}{y}" for x, y in ((a, b), (b, a)) if (x, y) not in directed]
        if missing:
            raise VizError(f"direction_pairs: pair {fid!r} has no directed feature {missing} in the "
                           f"ec_offdiag table (same run, same subjects expected)")
        k1, k2 = directed[(a, b)], directed[(b, a)]
        rows.append(PairedRow(label=f"{truncate_label(a)} → {truncate_label(b)}",
                              x1=md[k1], lo1=lo[k1], hi1=hi[k1],
                              x2=md[k2], lo2=lo[k2], hi2=hi[k2], tier=str(tier[fid])))
        ids.append(fid)
    return rows, ids, fell_back


def plot_direction_pairs(asym: pd.DataFrame, offdiag: pd.DataFrame, *, n_top: int | None = DIRECTION_PAIRS_TOP_N,
                         title: str | None = None, alpha: float = SIGNIFICANCE_ALPHA) -> Figure:
    """The two directed contrasts (``a->b``, ``b->a``) behind each top asymmetry pair, as paired dots + CIs.

    An ``ec_asym`` cell is a difference of differences and cannot say which
    direction moved; this figure draws, for the top-``n_top`` FDR-significant
    pairs by ``|t|`` (all pairs when ``n_top`` is None; top-``n_top`` overall when
    none is significant, stated in the title), the directed ``mean_diff`` of
    ``a->b`` and of ``b->a`` from the ``ec_offdiag`` table with their 95% CIs, one
    row per pair labelled ``a → b`` plus the pair's tier stars. Rows are sorted
    by the asymmetry ``|t|``. See :func:`direction_pair_rows` for the lookup and
    its errors. Returns a figure with one axes.
    """
    rows, _, fell_back = direction_pair_rows(asym, offdiag, n_top=n_top, alpha=alpha)
    n_sig = int((asym["p_fdr"].to_numpy(dtype=float) < alpha).sum())
    if fell_back:
        sub = (f"no pair is FDR-significant at {alpha:g}; showing the top {len(rows)} of {len(asym)} "
               f"pairs by asymmetry |t|")
    else:
        sub = f"top {len(rows)} of {n_sig} FDR-significant pairs (of {len(asym)}) by asymmetry |t|"
    sub += "\ndots = directed mean_diff of a→b and of b→a (95% CI), from ec_offdiag"
    return plot_paired_contrasts(rows, series_labels=("a → b", "b → a"),
                                 xlabel="directed mean_diff (second − first folder)",
                                 title=title or "Direction behind the asymmetry", subtitle=sub, alpha=alpha)


# --- registry -------------------------------------------------------------------

@dataclass(frozen=True)
class FigureSpec:
    """One figure the render stage can draw for an analysis.

    ``requires`` lists ``"<table>:<column>"`` needs (``features:t``,
    ``edges:component_id`` …) checked against the block's tables; ``kinds`` the
    block kinds it applies to (``None`` = all); ``only_blocks`` restricts the
    figure to named blocks (``None`` = any); ``requires_blocks`` names *other*
    blocks that must exist in the same run (``direction_pairs`` on ``ec_asym``
    needs ``ec_offdiag``). ``draw(results, block_name, grouping, order) -> Figure``;
    ``option_names`` lists the :func:`render_run` render options the figure takes
    as extra keyword arguments (``bsr_threshold`` for the PLSC BSR figures).
    ``requires_rows`` names tables that must have rows (an empty one skips the
    figure with a warning); ``per_outcome`` draws one figure per outcome of a
    ``regression_cv`` block, ``draw(..., outcome=<name>)``, saved as
    ``<name>_<outcome>``.
    """

    name: str
    draw: Callable[..., Figure]
    requires: tuple[str, ...]
    kinds: frozenset | None = None
    only_blocks: frozenset | None = None
    requires_blocks: tuple[str, ...] = ()
    option_names: tuple[str, ...] = ()
    requires_rows: tuple[str, ...] = ()
    per_outcome: bool = False


def _draw_matrix_masked(mask):
    def draw(res, block, grouping, order):
        feats = res.blocks[block].features
        return plot_matrix(feats, roi_names_of(res), value="t", mask=mask, grouping=grouping,
                           order=order, title=f"{res.run_id} · {block}", mirror_pairs=pair_mirror(block))
    return draw


def _draw_within_bars(res, block, grouping, order):
    what = "self-connections" if block in SELF_BLOCKS else "within-group mean edge"
    return plot_within_bars(res.blocks[block].features, roi_names=roi_names_of(res), grouping=grouping,
                            order=order, title=f"{res.run_id} · {block}: {what}")


def _draw_reliability(res, block, grouping, order):
    paired = res.manifest.get("design") == "paired"     # D25 amendment 2026-12-07: descriptive for a paired d
    return plot_reliability_effect(res.blocks[block].features,
                                   title=f"{res.run_id} · {block}: |d| vs reliability (D25)"
                                   + (f"\n{PAIRED_CEILING_NOTE}" if paired else ""))


def _draw_null_max_abs_t(res, block, grouping, order):
    blk = res.blocks[block]
    null = blk.permnull["max_abs_t"].to_numpy(dtype=float)
    observed = float(np.nanmax(np.abs(blk.features["t"].to_numpy(dtype=float))))
    thr = float(np.quantile(null[np.isfinite(null)], 1 - SIGNIFICANCE_ALPHA))
    return plot_null_histogram(null, observed, label="max |t| over features",
                               threshold=thr, threshold_label=f"FWER {SIGNIFICANCE_ALPHA:g} threshold "
                                                              f"(null 95th pct) = {thr:.3g}",
                               title=f"{res.run_id} · {block}")


def _draw_cv_folds(res, block, grouping, order):
    pooled = _mget(res.manifest, "pooled_metrics", block)
    return plot_cv_folds(res.blocks[block].cv_folds, pooled, title=f"{res.run_id} · {block}: CV folds")


def _draw_null_bac_auc(res, block, grouping, order):
    blk = res.blocks[block]
    pooled = _mget(res.manifest, "pooled_metrics", block)
    p = _mget(res.manifest, "p_perm", block)
    panels = [{"null": blk.permnull[m].to_numpy(dtype=float), "observed": manifest_float(pooled[m]),
               "label": f"pooled {m.upper()}", "p": manifest_float(p[m])} for m in ("bac", "auc")]
    return plot_null_histograms(panels, title=f"{res.run_id} · {block}")


def _draw_coef_matrix(res, block, grouping, order):
    feats = res.blocks[block].features
    return plot_matrix(feats, roi_names_of(res), value="mean_coef", alpha_column="selection_frequency",
                       grouping=grouping, order=order, title=f"{res.run_id} · {block}",
                       mirror_pairs=pair_mirror(block))


def _draw_coef_bars(res, block, grouping, order):
    return plot_coef_bars(res.blocks[block].features, roi_names=roi_names_of(res), grouping=grouping,
                          order=order, title=f"{res.run_id} · {block}")


def _draw_component_top(res, block, grouping, order):
    blk = res.blocks[block]
    cid = int(blk.components["component_id"].iloc[0]) if not blk.components.empty else 0
    return plot_nbs_component(blk.edges, blk.components, roi_names_of(res), component_id=cid,
                              grouping=grouping, order=order, title=f"{res.run_id} · {block}",
                              mirror_pairs=pair_mirror(block))


def _draw_null_max_stat(res, block, grouping, order):
    blk = res.blocks[block]
    null = blk.permnull["max_stat"].to_numpy(dtype=float)
    stat = res.manifest.get("statistic", "statistic")
    if blk.components.empty:
        observed, p = float("nan"), None
    else:
        observed = float(blk.components["statistic"].iloc[0])
        p = float(blk.components["p_fwer"].iloc[0])
    thr = float(np.quantile(null[np.isfinite(null)], 1 - SIGNIFICANCE_ALPHA))
    return plot_null_histogram(null, observed, label=f"max component {stat}", p=p, threshold=thr,
                               threshold_label=f"FWER {SIGNIFICANCE_ALPHA:g} threshold = {thr:.3g}",
                               title=f"{res.run_id} · {block}")


def _draw_direction_pairs(res, block, grouping, order):
    if "ec_offdiag" not in res.blocks:
        raise VizError(f"{res.run_id}: direction_pairs on {block!r} needs the ec_offdiag block in the same run")
    # a grouped (D13) run has ≤ 45 pairs: draw the whole block; ROI-level runs keep the top-N
    n_top = None if is_grouped(res) else DIRECTION_PAIRS_TOP_N
    return plot_direction_pairs(res.blocks[block].features, res.blocks["ec_offdiag"].features,
                                n_top=n_top, title=f"{res.run_id} · {block}: direction behind the asymmetry")


def _draw_tuning_curve(res, block, grouping, order):
    blk = res.blocks[block]
    return plot_tuning_curve(blk.sweep, blk.nested_folds, _mget(res.manifest, "nested_pooled", block),
                             n_features=int(_mget(res.manifest, "per_block", block)["n_features"]),
                             title=f"{res.run_id} · {block}: tuning (D27)")


def plsc_lv_table(saliences: pd.DataFrame, lv: int = 1) -> pd.DataFrame:
    """One LV's rows of a PLSC ``saliences_`` table, indexed by ``feature_id`` (a
    per-feature table like ``features_``, so the matrix machinery applies)."""
    _require(saliences, ("feature_id", "lv"), "plsc_lv_table")
    rows = saliences[saliences["lv"].astype(int) == int(lv)]
    if rows.empty:
        raise VizError(f"plsc_lv_table: LV {lv} is not in the saliences table")
    return rows.set_index("feature_id")


def plsc_mirror(block: str) -> str | None:
    """Mirror mode for a PLSC block: the deduplicated ``fc`` pairs are symmetric (``"copy"``)."""
    return "copy" if block in PLSC_SYMMETRIC_BLOCKS else pair_mirror(block)


def plot_bsr_bars(features: pd.DataFrame, roi_names: Sequence[str], *, threshold: float = DEFAULT_BSR_THRESHOLD,
                  grouping: RoiGrouping | None = None, order: str = "file",
                  title: str | None = None) -> Figure:
    """One bar per diagonal feature (``ec_self`` / ``ec_self_group`` / ``*_within``): its BSR.

    ``features`` is one LV's saliences (:func:`plsc_lv_table`) of a within-kind
    block. Bars follow ``roi_names`` (or the group order with ``order="group"``);
    |BSR| < ``threshold`` is drawn in the mask grey, red / blue = positive /
    negative, dashed lines at ±threshold. A feature with a NaN BSR (boot SE NaN or
    0) has no bar; it is marked with a grey "×" on the zero line and counted in
    the subtitle. Tick labels up to 40 bars; above that a
    group colour strip under the bars (with a grouping) carries the identity. A
    diagonal of 132 cells cannot be read, which is why this is bars, not a matrix.
    """
    _require(features, ("roi_source", "roi_target", "bsr"), "plot_bsr_bars")
    if block_kind(features) != "within":
        raise VizError("plot_bsr_bars: not a diagonal block (features are not all src == tgt)")
    if order not in ORDERS:
        raise VizError(f"order must be one of {ORDERS}, got {order!r}")
    if order == "group" and grouping is None:
        raise VizError("plot_bsr_bars: order='group' needs a grouping")
    bsr = pd.Series(features["bsr"].to_numpy(dtype=float), index=features["roi_source"].astype(str))
    names = _bar_order(bsr.index.tolist(), roi_names, grouping, order)
    vals = bsr.reindex(names).to_numpy(dtype=float)
    n = len(names)
    colours = [MASKED_COLOUR if not (np.isfinite(v) and abs(v) >= threshold)
               else (POSITIVE_COLOUR if v > 0 else NEGATIVE_COLOUR) for v in vals]
    fig, ax = _vertical_bars(names, vals, colours, grouping=grouping, order=order,
                             ylabel="bootstrap ratio (LV1)")
    for t in (threshold, -threshold):
        ax.axhline(t, color=THRESHOLD_COLOUR, linestyle="--", linewidth=0.9)
    missing = ~np.isfinite(vals)
    if missing.any():                                  # R148: a NaN BSR is marked, not an empty slot
        ax.scatter(np.flatnonzero(missing), np.zeros(int(missing.sum())), marker="x", s=22,
                   color=NAN_MARK_COLOUR, linewidths=1.2, zorder=4)
    n_sig = int((np.isfinite(vals) & (np.abs(vals) >= threshold)).sum())
    sub = (f"|BSR| ≥ {threshold:g}: {n_sig} of {n} (grey = below)"
           + (f", {int(missing.sum())} NaN (× on the zero line)" if missing.any() else "") + "\n"
           "+ = higher in the LV's positive direction (task: in the second folder)")
    ax.set_title((title + "\n" if title else "") + sub, fontsize=10)
    return fig


def _draw_bsr_matrix(res, block, grouping, order, bsr_threshold=DEFAULT_BSR_THRESHOLD):
    feats = plsc_lv_table(res.blocks[block].saliences, 1)
    shown = feats["bsr"].abs() >= bsr_threshold          # NaN BSR → False → grey (grey_nan)
    return plot_matrix(feats, roi_names_of(res), value="bsr", grouping=grouping, order=order,
                       title=f"{res.run_id} · {block}: LV1 bootstrap ratios",
                       mirror_pairs=plsc_mirror(block), value_label="BSR (LV1)",
                       shown=shown, shown_label=f"|BSR| ≥ {bsr_threshold:g}", grey_nan=True)


def _draw_bsr_bars(res, block, grouping, order, bsr_threshold=DEFAULT_BSR_THRESHOLD):
    return plot_bsr_bars(plsc_lv_table(res.blocks[block].saliences, 1), roi_names_of(res),
                         threshold=bsr_threshold, grouping=grouping, order=order,
                         title=f"{res.run_id} · {block}: LV1 bootstrap ratios")


def _draw_design_scores(res, block, grouping, order):
    blk = res.blocks[block]
    what = "design scores" if blk.mode == "task" else "LV correlations"
    return plot_design_scores(blk.design, blk.lvs, mode=blk.mode, lv=1,
                              title=f"{res.run_id} · {block}: {what}")


def _draw_null_singular_value(res, block, grouping, order):
    blk = res.blocks[block]
    lvs = blk.lvs.sort_values("lv").head(MAX_NULL_PANELS)
    panels = []
    for _, r in lvs.iterrows():
        lv = int(r["lv"])
        null = blk.permnull.loc[blk.permnull["lv"].astype(int) == lv, "singular_value"].to_numpy(dtype=float)
        p = float(r["p_perm"])
        panels.append({"null": null, "observed": float(r["singular_value"]),
                       "label": f"LV{lv} singular value", "p": p if np.isfinite(p) else None})
    return plot_null_histograms(panels, title=f"{res.run_id} · {block}: permutation null")


def regression_mirror(block: str) -> str | None:
    """Mirror mode for a continuous-regression block: the deduplicated ``fc`` pairs are symmetric (``"copy"``)."""
    return "copy" if block in REGRESSION_SYMMETRIC_BLOCKS else pair_mirror(block)


def _draw_regression_matrix(mask):
    column = {"fdr": "p_perm_fdr", "fwer": "p_perm_fwer"}[mask]
    what = {"fdr": "BH-FDR on the permutation p", "fwer": "max-T FWER"}[mask]

    def draw(res, block, grouping, order):
        feats = res.blocks[block].features
        shown = pd.Series(feats[column].to_numpy(dtype=float) < SIGNIFICANCE_ALPHA, index=feats.index)
        outcome = (res.manifest.get("outcome") or {}).get("column", "outcome")
        return plot_matrix(feats, roi_names_of(res), value="t", grouping=grouping, order=order,
                           title=f"{res.run_id} · {block}: t of {outcome} (full model)",
                           mirror_pairs=regression_mirror(block), value_label=f"t ({outcome})",
                           shown=shown, shown_label=f"{what} < {SIGNIFICANCE_ALPHA:g}")
    return draw


def _draw_partial_r_bars(res, block, grouping, order):
    what = "self-connections" if block in SELF_BLOCKS else "within-group mean edge"
    outcome = (res.manifest.get("outcome") or {}).get("column", "outcome")
    return plot_within_bars(res.blocks[block].features, value="partial_r", fdr_column="p_perm_fdr",
                            value_label=f"partial r with {outcome} (given the covariates)",
                            roi_names=roi_names_of(res), grouping=grouping, order=order,
                            title=f"{res.run_id} · {block}: {what}\n* = BH-FDR on p_perm, ** = max-T FWER")


def _draw_regression_reliability(res, block, grouping, order):
    return plot_reliability_effect(res.blocks[block].features, effect="partial_r", fdr_column="p_perm_fdr",
                                   title=f"{res.run_id} · {block}: |partial r| vs reliability (D25)")


def _draw_family_null(res, family: str):
    """The max-|t| null of a continuous-regression correction family against the family's largest observed |t|."""
    null = res.families.nulls[family]["max_abs_t"].to_numpy(dtype=float)
    rows = res.families.table[res.families.table["family"] == family]
    observed = float(np.nanmax(np.abs(rows["t"].to_numpy(dtype=float))))
    thr = float(np.quantile(null[np.isfinite(null)], 1 - SIGNIFICANCE_ALPHA))
    members = ", ".join(f"{b} ({int((rows['block'] == b).sum())})" for b in dict.fromkeys(rows["block"]))
    return plot_null_histogram(null, observed, label=f"max |t| over the family's {len(rows)} features",
                               threshold=thr, threshold_label=f"FWER {SIGNIFICANCE_ALPHA:g} threshold "
                                                              f"(null 95th pct) = {thr:.3g}",
                               title=f"{res.run_id} · family {family}: {members}")


def cv_outcomes(block) -> list[str]:
    """A ``regression_cv`` block's outcomes, in the run's order (its ``cv_summary`` rows)."""
    return [str(o) for o in block.cv_summary["outcome"]]


def cv_outcome_table(features: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """One outcome's rows of a ``regression_cv`` ``features_`` table (long: one row per feature
    per outcome), indexed by ``feature_id`` — a per-feature table the matrix machinery takes."""
    _require(features, ("feature_id", "outcome"), "cv_outcome_table")
    rows = features[features["outcome"].astype(str) == str(outcome)]
    if rows.empty:
        raise VizError(f"cv_outcome_table: outcome {outcome!r} is not in the features table")
    return rows.set_index("feature_id")


def has_roi_geometry(table: pd.DataFrame) -> bool:
    """True when ``roi_source`` / ``roi_target`` / ``is_diagonal`` place every feature on the matrix.

    A derived feature with the runner's default ``feature_meta`` (``roi_source`` =
    ``roi_target`` = its column name, ``is_diagonal`` False) has none: it is neither a
    self-connection nor an edge, so no matrix or bar figure can place it.
    """
    if table.empty or not {"roi_source", "roi_target", "is_diagonal"} <= set(table.columns):
        return False
    same = (table["roi_source"].astype(str) == table["roi_target"].astype(str)).to_numpy()
    return bool((same == table["is_diagonal"].to_numpy(dtype=bool)).all())


def cv_roi_names(results: Results, block: str | None = None) -> list[str]:
    """Node order for a ``regression_cv`` run: the source bundle's ``roi_names`` when the manifest
    has them, else the ROIs of the features (``block``, or every block with ROI geometry) in
    order of first appearance — the bundle order for features exported in bundle order."""
    if results.manifest.get("source_bundles"):
        return roi_names_of(results)
    names: dict[str, None] = {}
    for b in [block] if block is not None else list(results.blocks):
        feats = results.blocks[b].features
        if feats.empty:
            continue
        one = cv_outcome_table(feats, feats["outcome"].iloc[0])
        if block is None and not has_roi_geometry(one):
            continue
        for s, t in zip(one["roi_source"].astype(str), one["roi_target"].astype(str)):
            names.setdefault(s)
            names.setdefault(t)
    if not names:
        raise VizError(f"{results.run_id}: no block carries ROI geometry (feature_meta roi_source / "
                       "roi_target / is_diagonal); there are no ROIs to draw or group")
    return list(names)


def _draw_r2_repeats(res, block, grouping, order):
    blk = res.blocks[block]
    return plot_cv_r2(blk.cv_metrics, blk.cv_summary, title=f"{res.run_id} · {block}: out-of-fold R² per repeat")


def _draw_null_r2_mean(res, block, grouping, order):
    blk = res.blocks[block]
    summary = blk.cv_summary.set_index(blk.cv_summary["outcome"].astype(str))
    panels = []
    for out in cv_outcomes(blk):
        null = blk.permnull.loc[blk.permnull["outcome"].astype(str) == out, "r2_mean"].to_numpy(dtype=float)
        p = float(summary.loc[out, "p_perm"])
        panels.append({"null": null, "observed": float(summary.loc[out, "r2_mean"]),
                       "label": f"{out}: mean R² over repeats", "p": p if np.isfinite(p) else None})
    head = f"{res.run_id} · {block}: whole-pipeline permutation null"
    if len(panels) > 1:
        head += "\nfamily-wise p (max over outcomes): " + ", ".join(
            f"{out} {float(summary.loc[out, 'p_perm_family']):.3g}" for out in cv_outcomes(blk))
    return plot_null_histograms(panels, title=head)


def _draw_predicted_observed(res, block, grouping, order):
    blk = res.blocks[block]
    return plot_predicted_observed(blk.predictions, blk.cv_summary,
                                   title=f"{res.run_id} · {block}: out-of-fold predictions")


def _draw_pattern_matrix(res, block, grouping, order, outcome):
    feats = cv_outcome_table(res.blocks[block].features, outcome)
    return plot_matrix(feats, cv_roi_names(res, block), value="haufe_pattern",
                       alpha_column="selection_frequency", grouping=grouping, order=order,
                       title=f"{res.run_id} · {block}: Haufe pattern for {outcome} ({CV_PATTERN_NOTE})",
                       mirror_pairs=regression_mirror(block), value_label="Haufe pattern")


def _draw_pattern_bars(res, block, grouping, order, outcome):
    return plot_coef_bars(cv_outcome_table(res.blocks[block].features, outcome),
                          roi_names=cv_roi_names(res, block), grouping=grouping, order=order,
                          title=f"{res.run_id} · {block}: Haufe pattern for {outcome} ({CV_PATTERN_NOTE})",
                          value="haufe_pattern", value_label="Haufe pattern (mean over the outer fits)",
                          sign_note=f"+ = a higher value goes with a higher predicted {outcome}")


_BETWEEN = frozenset({"directed", "pair"})
_MU_FEAT = ("features:roi_source", "features:roi_target", "features:t")
_CV_PATTERN = ("features:feature_id", "features:outcome", "features:roi_source", "features:roi_target",
               "features:haufe_pattern", "features:selection_frequency")
FIGURES: dict[str, list[FigureSpec]] = {
    MASSUNIV_ANALYSIS: [
        FigureSpec("matrix_t_fdr", _draw_matrix_masked("fdr"), _MU_FEAT + ("features:p_fdr",), _BETWEEN),
        FigureSpec("matrix_t_fwer", _draw_matrix_masked("fwer"), _MU_FEAT + ("features:p_perm_fwer",), _BETWEEN),
        FigureSpec("within_bars", _draw_within_bars,
                   ("features:roi_source", "features:cohens_d", "features:p_fdr", "features:p_perm_fwer"),
                   frozenset({"within"})),
        FigureSpec("reliability_effect", _draw_reliability,
                   ("features:reliability_icc_c", "features:cohens_d", "features:p_fdr", "features:p_perm_fwer")),
        FigureSpec("null_max_abs_t", _draw_null_max_abs_t, ("permnull:max_abs_t", "features:t")),
        FigureSpec("direction_pairs", _draw_direction_pairs,
                   ("features:roi_source", "features:roi_target", "features:t", "features:p_fdr",
                    "features:p_perm_fwer"),
                   frozenset({"pair"}), only_blocks=frozenset(ANTISYMMETRIC_PAIR_BLOCKS),
                   requires_blocks=("ec_offdiag",)),
    ],
    CLASSIFICATION_ANALYSIS: [
        FigureSpec("cv_folds", _draw_cv_folds, ("cv_folds:bac", "cv_folds:auc")),
        FigureSpec("null_bac_auc", _draw_null_bac_auc, ("permnull:bac", "permnull:auc")),
        FigureSpec("coef_matrix", _draw_coef_matrix,
                   ("features:roi_source", "features:roi_target", "features:mean_coef",
                    "features:selection_frequency"), _BETWEEN),
        FigureSpec("coef_bars", _draw_coef_bars,
                   ("features:roi_source", "features:mean_coef", "features:selection_frequency"),
                   frozenset({"within"})),
    ],
    NBS_ANALYSIS: [
        FigureSpec("component_top", _draw_component_top,
                   ("edges:roi_source", "edges:roi_target", "edges:t", "edges:suprathreshold",
                    "edges:component_id", "components:p_fwer"), _BETWEEN),
        FigureSpec("null_max_stat", _draw_null_max_stat, ("permnull:max_stat", "components:statistic")),
    ],
    TUNING_ANALYSIS: [
        FigureSpec("tuning_curve", _draw_tuning_curve,
                   ("sweep:top_k", "sweep:C", "sweep:bac", "nested_folds:chosen_top_k",
                    "nested_folds:chosen_C")),
    ],
    PLSC_ANALYSIS: [
        FigureSpec("bsr_matrix", _draw_bsr_matrix,
                   ("saliences:feature_id", "saliences:roi_source", "saliences:roi_target", "saliences:bsr"),
                   _BETWEEN, option_names=("bsr_threshold",)),
        FigureSpec("bsr_bars", _draw_bsr_bars,
                   ("saliences:feature_id", "saliences:roi_source", "saliences:bsr"),
                   frozenset({"within"}), option_names=("bsr_threshold",)),
        FigureSpec("design_scores", _draw_design_scores,
                   ("design:lv", "design:ci_lo", "design:ci_hi", "lvs:p_perm")),
        FigureSpec("null_singular_value", _draw_null_singular_value,
                   ("permnull:singular_value", "lvs:singular_value")),
    ],
    REGRESSION_ANALYSIS: [
        FigureSpec("matrix_t_fdr", _draw_regression_matrix("fdr"), _MU_FEAT + ("features:p_perm_fdr",), _BETWEEN),
        FigureSpec("matrix_t_fwer", _draw_regression_matrix("fwer"), _MU_FEAT + ("features:p_perm_fwer",),
                   _BETWEEN),
        FigureSpec("partial_r_bars", _draw_partial_r_bars,
                   ("features:roi_source", "features:partial_r", "features:p_perm_fdr", "features:p_perm_fwer"),
                   frozenset({"within"})),
        FigureSpec("reliability_effect", _draw_regression_reliability,
                   ("features:reliability_icc_c", "features:partial_r", "features:p_perm_fdr",
                    "features:p_perm_fwer")),
        FigureSpec("null_max_abs_t", _draw_null_max_abs_t, ("permnull:max_abs_t", "features:t")),
    ],
    CVREGRESSION_ANALYSIS: [
        FigureSpec("r2_repeats", _draw_r2_repeats, ("cv_metrics:r2", "cv_summary:r2_mean", "cv_summary:p_perm")),
        FigureSpec("null_r2_mean", _draw_null_r2_mean,
                   ("permnull:r2_mean", "cv_summary:r2_mean", "cv_summary:p_perm", "cv_summary:p_perm_family")),
        FigureSpec("predicted_observed", _draw_predicted_observed,
                   ("predictions:y_target", "predictions:y_pred", "cv_summary:r_mean", "cv_summary:r2_mean"),
                   requires_rows=("predictions",)),
        FigureSpec("pattern_matrix", _draw_pattern_matrix, _CV_PATTERN, _BETWEEN, per_outcome=True),
        FigureSpec("pattern_bars", _draw_pattern_bars, _CV_PATTERN, frozenset({"within"}), per_outcome=True),
    ],
}


def roi_names_of(results: Results) -> list[str]:
    """Node order for back-projection: ``manifest["source_bundles"][<first folder>]["roi_names"]``."""
    bundles = results.manifest.get("source_bundles") or {}
    if not bundles:
        raise VizError(f"{results.run_id}: manifest has no source_bundles; cannot recover roi_names")
    first = next(iter(bundles.values()))
    names = first.get("roi_names")
    if not names:
        raise VizError(f"{results.run_id}: source bundle meta has no roi_names")
    return list(names)


def is_grouped(results: Results) -> bool:
    """True when the artifact was computed on a D13-grouped bundle (its ROIs are the groups)."""
    bundles = results.manifest.get("source_bundles") or {}
    return any("grouping" in (b or {}) for b in bundles.values())


def offered_figures(results: Results, block: str) -> list[FigureSpec]:
    """The registry entries whose requirements this block's tables satisfy (results format §3.8)."""
    analysis = results.manifest.get("analysis")
    if analysis not in FIGURES:
        raise VizError(f"{results.run_id}: unknown analysis {analysis!r}; "
                       f"render_run knows {list(FIGURES)}")
    return [spec for spec in _applicable(results, block) if not _empty_tables(results.blocks[block], spec)]


def _applicable(results: Results, block: str) -> list[FigureSpec]:
    """The registry entries whose kind, block and column requirements this block meets (rows not checked)."""
    blk = results.blocks[block]
    kind = _kind_of_block(blk)
    out = []
    for spec in FIGURES[results.manifest.get("analysis")]:
        if spec.kinds is not None and (kind is None or kind not in spec.kinds):
            continue
        if spec.only_blocks is not None and block not in spec.only_blocks:
            continue
        if any(other not in results.blocks for other in spec.requires_blocks):
            continue
        if all(_has(blk, req) for req in spec.requires):
            out.append(spec)
    return out


def _empty_tables(blk, spec: FigureSpec) -> list[str]:
    return [table for table in spec.requires_rows if getattr(blk, table).empty]


def render_run(results_dir: str | Path, out_dir: str | Path | None = None, fmt: str = "png",
               grouping: RoiGrouping | str | Path | None = None,
               order: str | None = None, dpi: int = 150,
               bsr_threshold: float = DEFAULT_BSR_THRESHOLD) -> list[Path]:
    """Replay a results directory into figures; return the written paths.

    Reads the artifact with :func:`read_results`, dispatches on
    ``manifest["analysis"]``, draws every offered figure for every block and
    saves ``<out_dir>/<analysis>__<block>__<figure>.<fmt>`` (``out_dir`` defaults
    to ``<results_dir>/figures/``). ``grouping`` — a :class:`RoiGrouping` or a
    group-file path resolved with :func:`load_roi_groups` against the manifest's
    ``roi_names`` — adds the group colour strip to every matrix figure; ``order``
    defaults to ``"group"`` when a grouping is given, else ``"file"``. A grouped
    artifact (D13) refuses a grouping: its ROIs already are the groups. An
    unknown ``analysis`` raises. ``bsr_threshold`` (PLSC only; default 2.58) greys
    bootstrap ratios with ``|BSR|`` below it — pass a stricter cut to match a
    published analysis; the file names do not change, so render into another ``out_dir``
    to keep both. A continuous-regression artifact with correction families also gets one
    ``<analysis>__family_<name>__null_max_abs_t`` histogram per family. A cross-validated
    regression artifact gets one ``pattern_matrix`` / ``pattern_bars`` file per outcome
    (``<analysis>__<block>__pattern_matrix_<outcome>``); its ROIs come from the features'
    ``feature_meta`` (:func:`cv_roi_names`), and a block whose features carry no ROI geometry
    gets no pattern figure (a warning says so). A figure whose table is empty
    (``predicted_observed`` without ``predictions_`` rows) is skipped with a warning.
    """
    res = read_results(results_dir)
    analysis = res.manifest.get("analysis")
    if analysis not in FIGURES:
        raise VizError(f"{res.run_id}: unknown analysis {analysis!r}; render_run knows {list(FIGURES)}")
    if grouping is not None and is_grouped(res):
        raise VizError(f"{res.run_id}: the artifact is already grouped (its ROIs are the D13 groups); "
                       f"do not pass a grouping")
    names = cv_roi_names(res) if analysis == CVREGRESSION_ANALYSIS and grouping is not None else None
    if isinstance(grouping, (str, Path)):
        grouping = load_roi_groups(grouping, names or roi_names_of(res))
    if grouping is not None:
        grouping.membership(names or roi_names_of(res))       # names must match the artifact's ROIs
    order = order or ("group" if grouping is not None else "file")
    if order not in ORDERS:
        raise VizError(f"order must be one of {ORDERS}, got {order!r}")

    out = Path(out_dir) if out_dir is not None else res.path / "figures"
    out.mkdir(parents=True, exist_ok=True)
    options = {"bsr_threshold": float(bsr_threshold)}
    written: list[Path] = []
    for block in res.blocks:
        blk = res.blocks[block]
        if analysis == CVREGRESSION_ANALYSIS and _kind_of_block(blk) is None:
            warnings.warn(f"{res.run_id} · {block}: no pattern figure — the features carry no ROI geometry "
                          "(feature_meta roi_source / roi_target / is_diagonal)", stacklevel=2)
        for spec in _applicable(res, block):
            empty = _empty_tables(blk, spec)
            if empty:
                warnings.warn(f"{res.run_id} · {block}: {spec.name} skipped — no rows in {', '.join(empty)}",
                              stacklevel=2)
                continue
            kw = {k: options[k] for k in spec.option_names}
            for tag, extra in (_outcome_tags(blk) if spec.per_outcome else [("", {})]):
                fig = spec.draw(res, block, grouping, order, **kw, **extra)
                path = out / f"{analysis}__{block}__{spec.name}{tag}.{fmt}"
                fig.savefig(path, dpi=dpi)
                written.append(path)
    if analysis == REGRESSION_ANALYSIS and res.families is not None:
        for family in res.families.nulls:
            path = out / f"{analysis}__family_{family}__null_max_abs_t.{fmt}"
            _draw_family_null(res, family).savefig(path, dpi=dpi)
            written.append(path)
    return written


# --- internals -----------------------------------------------------------------

def _require(table: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise VizError(f"{what}: missing column(s) {missing}; have {list(table.columns)}")


def _mget(manifest: dict, *keys):
    node = manifest
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            raise VizError(f"manifest lacks {'.'.join(map(str, keys))!r}")
        node = node[k]
    return node


def _has(block, requirement: str) -> bool:
    table, _, column = requirement.partition(":")
    df = getattr(block, table, None)
    return isinstance(df, pd.DataFrame) and column in df.columns


def _outcome_tags(block) -> list[tuple[str, dict]]:
    """``[("_<outcome>", {"outcome": <outcome>}), ...]`` for a per-outcome figure; outcome names are
    made file-safe (anything outside ``[A-Za-z0-9._-]`` becomes ``-``), and two that collide raise."""
    tags = [(re.sub(r"[^A-Za-z0-9._-]+", "-", out).strip("-") or "outcome", out) for out in cv_outcomes(block)]
    if len({t for t, _ in tags}) != len(tags):
        raise VizError(f"outcome names {[o for _, o in tags]} collide as file names {[t for t, _ in tags]}")
    return [(f"_{t}", {"outcome": out}) for t, out in tags]


def _kind_of_block(block) -> str | None:
    feats = getattr(block, "features", None)              # regression_cv: long, one row per feature per outcome
    if isinstance(feats, pd.DataFrame) and {"feature_id", "outcome"} <= set(feats.columns):
        if feats.empty:
            return None
        one = cv_outcome_table(feats, feats["outcome"].iloc[0])
        if not has_roi_geometry(one):
            return None
        try:
            return block_kind(one)
        except VizError:                                   # a derived block mixing kinds: no pattern figure
            return None
    for table in ("features", "edges"):
        df = getattr(block, table, None)
        if isinstance(df, pd.DataFrame) and {"roi_source", "roi_target"} <= set(df.columns):
            return block_kind(df)
    sal = getattr(block, "saliences", None)             # PLSC: long table, one LV is enough
    if isinstance(sal, pd.DataFrame) and {"feature_id", "lv", "roi_source", "roi_target"} <= set(sal.columns):
        return block_kind(plsc_lv_table(sal, int(sal["lv"].min())))
    return None


def _check_groups(grouping: RoiGrouping) -> None:
    if grouping.K > MAX_GROUPS:
        raise VizError(f"group strip: {grouping.K} groups exceed the {MAX_GROUPS} the categorical "
                       f"palettes can tell apart (tab10 / tab20); merge groups first")


def group_palette(grouping: RoiGrouping) -> dict[str, tuple]:
    """``{group: RGBA}`` from ``tab10`` (K ≤ 10) or ``tab20`` (K ≤ 20)."""
    _check_groups(grouping)
    cmap = matplotlib.colormaps["tab10" if grouping.K <= 10 else "tab20"]
    return {g: cmap(k) for k, g in enumerate(grouping.group_names)}


def _rgba_image(M: np.ndarray, shown: np.ndarray, opacity: np.ndarray | None,
                present: np.ndarray | None = None):
    """Colour the matrix: diverging about zero, grey where masked, transparent where no feature.

    ``present`` (optional, boolean like ``M``): cells holding a feature; one whose value
    is NaN is drawn grey, not transparent (``plot_matrix(grey_nan=True)``, R148).
    """
    finite = np.isfinite(M)
    vmax = float(np.nanmax(np.abs(M))) if finite.any() else 1.0
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
    cmap = matplotlib.colormaps[DIVERGING_CMAP]
    rgba = cmap(norm(np.where(finite, M, 0.0)))
    rgba[~finite] = (0, 0, 0, 0)
    grey = mcolors.to_rgba(MASKED_COLOUR)
    rgba[finite & ~shown] = grey
    if opacity is not None:
        # A feature is "present" if it has an opacity, even when its value is NaN
        # (③ writes mean_coef = NaN for a never-selected feature); never selected
        # (opacity 0) is drawn in the mask grey so white always means "no feature".
        has_op = np.isfinite(opacity)
        op = np.where(has_op, opacity, 0.0)
        rgba[..., 3] = np.where(finite & has_op, op, 0.0)
        rgba[has_op & (op == 0)] = grey
    if present is not None:
        rgba[present & ~finite] = grey
    return rgba, norm, cmap


def _matrix_axes(N: int, with_strip: bool):
    side = float(np.clip(0.06 * N + 3, 5, 10))
    fig = Figure(figsize=(side + 1.5, side), constrained_layout=True)
    if not with_strip:
        return fig, fig.add_subplot()
    gs = fig.add_gridspec(2, 2, width_ratios=[0.035, 1], height_ratios=[1, 0.035], wspace=0.02, hspace=0.02)
    ax = fig.add_subplot(gs[0, 1])
    fig.add_subplot(gs[0, 0], sharey=ax, label="group_strip_rows")
    fig.add_subplot(gs[1, 1], sharex=ax, label="group_strip_cols")
    return fig, ax


def _decorate_matrix(fig: Figure, ax, names: list[str], grouping: RoiGrouping | None,
                     perm: np.ndarray, *, xlabel: str, ylabel: str) -> None:
    N = len(names)
    if N <= MAX_LABELLED_ROIS:
        ax.set_xticks(range(N), names, rotation=90, fontsize=7)
        ax.set_yticks(range(N), names, fontsize=7)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    if grouping is None:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return
    palette = group_palette(grouping)
    groups = [grouping.roi_to_group[r] for r in names]
    idx = np.array([grouping.group_names.index(g) for g in groups])
    listed = mcolors.ListedColormap([palette[g] for g in grouping.group_names])
    strips = {a.get_label(): a for a in fig.axes}
    rows, cols = strips["group_strip_rows"], strips["group_strip_cols"]
    rows.imshow(idx[:, None], cmap=listed, vmin=0, vmax=grouping.K - 1, aspect="auto",
                interpolation="nearest")
    cols.imshow(idx[None, :], cmap=listed, vmin=0, vmax=grouping.K - 1, aspect="auto",
                interpolation="nearest")
    for a in (rows, cols):
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    # the axis labels sit on the strip axes, outside the colour strip, so they
    # never collide with it (the main axes carries no label when a strip is drawn)
    rows.set_ylabel(ylabel)
    cols.set_xlabel(xlabel)
    # thin separators wherever adjacent ROIs belong to different groups
    for k in np.flatnonzero(idx[1:] != idx[:-1]):
        ax.axhline(k + 0.5, color="#000000", linewidth=0.4, alpha=0.6)
        ax.axvline(k + 0.5, color="#000000", linewidth=0.4, alpha=0.6)
    handles = [Patch(color=palette[g], label=f"{g} ({grouping.sizes[g]})") for g in grouping.group_names]
    fig.legend(handles=handles, loc="outside right upper", fontsize=8, frameon=False, title="ROI group")
