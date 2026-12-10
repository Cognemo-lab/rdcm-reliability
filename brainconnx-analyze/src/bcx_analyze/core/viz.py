"""Generic figures over interface-③ tables — feature-id-keyed, connectivity-blind.

The core half of the figure stage (results format §3.8: generic viz lives in the
core, feature-specific packages in the adapter). Every function here takes
*tables or arrays already read from a results artifact* and returns a
:class:`matplotlib.figure.Figure`. Nothing is recomputed: a null histogram is
drawn from the persisted ``permnull_`` table, a reliability scatter from the
``features_`` columns, a CV strip from ``cv_folds_``, a tuning curve from
``sweep_`` / ``nested_folds_``, a paired-contrast dot plot from rows the adapter
has already assembled from two tables, the cross-validated R² strip and the
predicted-vs-observed panels from ``cv_metrics_`` / ``cv_summary_`` / ``predictions_``. The only "derived" quantities are display
conveniences of the table itself (a quantile of the persisted null, the maximum
of a persisted column).

**Headless by construction.** Figures are built with
:class:`matplotlib.figure.Figure` directly — never ``pyplot`` — so there is no
global current-figure state and no display backend; the same code renders in a
test process and in a notebook. Save with ``fig.savefig(path)``.

Every function is defensive about the *documented* gaps of the artifact (an
all-NaN reliability column, a NaN ``auc`` on a single-class fold, a block with a
single feature) and draws what is there with an on-figure note, but a missing
column or an empty null is a hard :class:`VizError` naming the offender — a
figure must not quietly draw the wrong thing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

SIGNIFICANCE_ALPHA = 0.05
CHANCE_BAC = 0.5

# Okabe–Ito colours (colourblind-safe) for the three significance tiers.
TIER_COLOURS = {"none": "#8c8c8c", "fdr": "#E69F00", "fwer": "#D55E00"}
TIER_LABELS = {
    "none": "not significant",
    "fdr": f"FDR < {SIGNIFICANCE_ALPHA:g}",
    "fwer": f"FWER < {SIGNIFICANCE_ALPHA:g}",
}
OBSERVED_COLOUR = "#D55E00"
THRESHOLD_COLOUR = "#0072B2"
POOLED_COLOUR = "#D55E00"
_LINE_C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
PAIRED_COLOURS = ("#0072B2", "#D55E00")     # first / second series of a paired-contrast row
PAIRED_MARKERS = ("o", "s")
TIER_STARS = {"none": "", "fdr": "*", "fwer": "**"}


class VizError(Exception):
    """A figure cannot be drawn from what the artifact carries."""


# --- shared helpers -----------------------------------------------------------

def _require_columns(table: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise VizError(f"{what}: missing column(s) {missing}; have {list(table.columns)}")


def _finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def significance_tier(features: pd.DataFrame, alpha: float = SIGNIFICANCE_ALPHA, *,
                      fdr_column: str = "p_fdr") -> pd.Series:
    """Per-feature tier ``'fwer'`` / ``'fdr'`` / ``'none'`` from ``p_perm_fwer`` and ``p_fdr``.

    FWER takes precedence (it is the stricter control); a NaN p never counts as
    significant. Returns a categorical-like string Series aligned to ``features``.
    ``fdr_column`` names the FDR column (``p_perm_fdr`` for a continuous regression
    artifact, whose primary FDR is BH on the permutation p).
    """
    _require_columns(features, (fdr_column, "p_perm_fwer"), "significance_tier")
    fwer = features["p_perm_fwer"].to_numpy(dtype=float) < alpha
    fdr = features[fdr_column].to_numpy(dtype=float) < alpha
    tier = np.where(fwer, "fwer", np.where(fdr, "fdr", "none"))
    return pd.Series(tier, index=features.index, name="tier")


def manifest_float(value) -> float:
    """A manifest number as a float: ``None`` (how the manifest writes NaN / inf, R142) → NaN."""
    return float("nan") if value is None else float(value)


def _note(ax, text: str) -> None:
    """A small on-axes note (used for documented gaps, never for errors)."""
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes,
            fontsize=9, color="#555555", wrap=True)


# --- 1. permutation-null histogram ---------------------------------------------

def draw_null_histogram(ax, null, observed: float, *, label: str, p: float | None = None,
                        threshold: float | None = None, threshold_label: str | None = None,
                        bins: int = 30) -> None:
    """Draw one null histogram onto an existing ``ax`` (the building block).

    ``null`` is the persisted permutation null (one value per permutation);
    ``observed`` the statistic on the unpermuted data, drawn as a vertical line;
    ``p`` goes in the title when given; ``threshold`` (e.g. the null's 95th
    percentile = the FWER-0.05 cut for a max-statistic null) is a dashed line.
    """
    arr = _finite(null)
    if arr.size == 0:
        raise VizError(f"null histogram {label!r}: the null has no finite values")
    ax.hist(arr, bins=bins, color="#a6bddb", edgecolor="white", linewidth=0.5,
            label=f"permutation null (n = {arr.size})")
    if np.isfinite(observed):
        ax.axvline(observed, color=OBSERVED_COLOUR, linewidth=2,
                   label=f"observed = {observed:.3g}")
    else:
        _note(ax, "observed value is NaN")
    if threshold is not None and np.isfinite(threshold):
        ax.axvline(threshold, color=THRESHOLD_COLOUR, linestyle="--", linewidth=1.2,
                   label=threshold_label or f"threshold = {threshold:.3g}")
    title = label if p is None else f"{label}   p = {p:.3g}"
    ax.set_title(title)
    ax.set_xlabel(label)
    ax.set_ylabel("permutations")
    ax.legend(fontsize=8, frameon=False)


def plot_null_histogram(null, observed: float, *, label: str, p: float | None = None,
                        threshold: float | None = None, threshold_label: str | None = None,
                        title: str | None = None) -> Figure:
    """Histogram of a permutation null with the observed value as a vertical line.

    One panel. For a max-statistic null (mass-univariate ``max_abs_t``, NBS
    ``max_stat``) pass ``threshold=np.quantile(null, 0.95)`` — the FWER-0.05
    cut — and it is drawn dashed. ``p`` appears in the panel title.
    """
    fig = Figure(figsize=(6, 4), constrained_layout=True)
    ax = fig.add_subplot()
    draw_null_histogram(ax, null, observed, label=label, p=p, threshold=threshold,
                        threshold_label=threshold_label)
    if title:
        fig.suptitle(title)
    return fig


def plot_null_histograms(panels: Sequence[dict], *, title: str | None = None) -> Figure:
    """Several null histograms side by side (e.g. classification ``bac`` and ``auc``).

    Each panel is a dict with the keyword arguments of
    :func:`draw_null_histogram` plus ``null`` and ``observed``:
    ``{"null": ..., "observed": ..., "label": ..., "p": ..., "threshold": ...}``.
    Returns a figure with ``len(panels)`` axes.
    """
    if not panels:
        raise VizError("plot_null_histograms: no panels given")
    fig = Figure(figsize=(5 * len(panels), 4), constrained_layout=True)
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    for ax, panel in zip(axes, panels):
        spec = dict(panel)
        null = spec.pop("null")
        observed = spec.pop("observed")
        draw_null_histogram(ax, null, observed, **spec)
    if title:
        fig.suptitle(title)
    return fig


# --- 2. reliability vs effect (D25) ---------------------------------------------

def plot_reliability_effect(features: pd.DataFrame, *, title: str | None = None,
                            alpha: float = SIGNIFICANCE_ALPHA, effect: str = "cohens_d",
                            fdr_column: str = "p_fdr") -> Figure:
    """Scatter of per-feature reliability (x) against |Cohen's d| (y), by significance tier.

    The D25 point: a feature's *observable* effect is bounded by its reliability —
    the attenuation factor is ``disattenuation_ceiling = sqrt(reliability_icc_c)``
    (the ③ column) — so low-reliability features cannot show large effects, and a
    cluster of significant features at high reliability is partly a reliability
    story, not only an effect story. The ceiling curve ``sqrt(ICC)`` is drawn
    against a secondary (right) axis so the two scales are not confused.

    Columns used: ``reliability_icc_c``, ``cohens_d``, ``p_fdr``, ``p_perm_fwer``.
    An all-NaN reliability column (a block with no split half) yields a figure
    with the note instead of points; NaN effects are dropped.
    Returns a figure with two axes (the scatter and its twin for the ceiling).

    ``effect="partial_r"`` (continuous regression) plots ``|partial r|``: a correlation is bounded
    by ``sqrt(ICC)`` itself (outcome reliability taken as 1), so the ceiling is
    drawn on the scatter's own axis — a point above the curve is impossible
    unless the ICC is underestimated — and the twin axis is kept only for the
    shared layout. ``fdr_column`` picks the FDR tier column (``p_perm_fdr`` for continuous regression).
    """
    _require_columns(features, ("reliability_icc_c", effect, fdr_column, "p_perm_fwer"),
                     "plot_reliability_effect")
    is_r = effect == "partial_r"
    fig = Figure(figsize=(6.5, 4.5), constrained_layout=True)
    ax = fig.add_subplot()
    icc = features["reliability_icc_c"].to_numpy(dtype=float)
    d = np.abs(features[effect].to_numpy(dtype=float))
    tier = significance_tier(features, alpha, fdr_column=fdr_column).to_numpy()
    ok = np.isfinite(icc) & np.isfinite(d)

    if not ok.any():
        _note(ax, "no feature has both a finite reliability and a finite effect\n"
                  "(a block without a split half carries NaN reliability)")
    else:
        for name in ("none", "fdr", "fwer"):
            sel = ok & (tier == name)
            if sel.any():
                ax.scatter(icc[sel], d[sel], s=12, alpha=0.7, color=TIER_COLOURS[name],
                           label=f"{TIER_LABELS[name]} (n = {int(sel.sum())})",
                           edgecolors="none", zorder=3 if name != "none" else 2)
    ax.set_xlabel("reliability_icc_c (split-half ICC_c, per feature)")
    ax.set_ylabel("|partial r| (observed)" if is_r else "|Cohen's d| (observed)")
    ax.axvline(0.0, color="#cccccc", linewidth=0.8)
    ax.set_xlim(min(-0.05, np.nanmin(icc[ok]) if ok.any() else -0.05), 1.0)
    ax.set_ylim(bottom=0)

    ceil_ax = ax.twinx()
    xs = np.linspace(0.0, 1.0, 101)
    if is_r:
        ax.plot(xs, np.sqrt(xs), color="#000000", linestyle=":", linewidth=1.2,
                label="ceiling on |r| = sqrt(ICC)  (outcome reliability = 1)")
        ax.set_ylim(0, 1.05)
        ceil_ax.set_ylim(0, 1.05)
        ceil_ax.set_yticks([])
    else:
        ceil_ax.plot(xs, np.sqrt(xs), color="#000000", linestyle=":", linewidth=1.2,
                     label="disattenuation ceiling = sqrt(ICC)  [right axis]")
        ceil_ax.set_ylim(0, 1.05)
        ceil_ax.set_ylabel("attenuation factor on the observable effect (D25)")
    handles = ax.get_legend_handles_labels()
    handles2 = ceil_ax.get_legend_handles_labels()
    ax.legend(handles[0] + handles2[0], handles[1] + handles2[1], fontsize=8,
              frameon=False, loc="upper left")
    ax.set_title(title or "Effect size against reliability (D25)")
    return fig


# --- 3. per-fold CV metrics ----------------------------------------------------

def plot_cv_folds(cv_folds: pd.DataFrame, pooled: dict, *, title: str | None = None,
                  metrics: Sequence[str] = ("bac", "auc"), seed: int = 0) -> Figure:
    """Strip plot of per-fold ``bac`` / ``auc`` with the pooled value and the chance line.

    ``pooled`` is ``manifest["pooled_metrics"][block]`` (the pooled out-of-fold
    statistic — *not* the mean of the folds; with LOSO folds of two rows the
    per-fold values are coarse, which is why the pooled number is the one
    reported). NaN per-fold values (an AUC on a single-class fold) are dropped
    and counted in the label. Returns a figure with one axes.
    """
    _require_columns(cv_folds, list(metrics), "plot_cv_folds")
    for m in metrics:
        if m not in pooled:
            raise VizError(f"plot_cv_folds: pooled metrics lack {m!r}; have {sorted(pooled)}")
    rng = np.random.default_rng(seed)
    fig = Figure(figsize=(5, 4.5), constrained_layout=True)
    ax = fig.add_subplot()
    for k, m in enumerate(metrics):
        vals = cv_folds[m].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        n_nan = int(vals.size - finite.size)
        jitter = rng.uniform(-0.18, 0.18, size=finite.size)
        ax.scatter(k + jitter, finite, s=18, alpha=0.6, color="#0072B2", edgecolors="none",
                   label="per fold" if k == 0 else None, zorder=3)
        pv = manifest_float(pooled[m])
        ax.hlines(pv, k - 0.3, k + 0.3, color=POOLED_COLOUR, linewidth=2.5,
                  label="pooled out-of-fold" if k == 0 else None, zorder=4)
        ax.text(k + 0.32, pv, f"{pv:.3f}", va="center", fontsize=8, color=POOLED_COLOUR)
        if n_nan:
            ax.text(k, -0.04, f"{n_nan} NaN fold(s) dropped", ha="center", fontsize=7,
                    color="#555555", transform=ax.get_xaxis_transform())
    ax.axhline(CHANCE_BAC, color="#8c8c8c", linestyle="--", linewidth=1, label="chance (0.5)")
    ax.set_xticks(range(len(metrics)), [m.upper() for m in metrics])
    ax.set_xlim(-0.6, len(metrics) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(title or f"CV folds (n = {len(cv_folds)})")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    return fig


# --- 4. tuning curve -----------------------------------------------------------

def plot_tuning_curve(sweep: pd.DataFrame, nested_folds: pd.DataFrame | None = None,
                      nested_pooled: dict | None = None, *, n_features: int | None = None,
                      metric: str = "bac", title: str | None = None) -> Figure:
    """Pooled ``bac`` against ``top_k`` (log x), one line per ``C``, with the nested reference.

    The sweep is the **optimistic** curve (every point scored on the same test
    folds, §3.7); ``nested_pooled[metric]`` — the honest tuned accuracy — is the
    horizontal reference. The all-features grid point is stored in the sweep as
    the block's P (the runner clips ``None`` → P); when ``n_features`` is given
    that tick is labelled ``"all (P)"``. When ``nested_folds`` is given, the
    per-fold chosen ``(top_k, C)`` are annotated with their counts (how
    concentrated the choices are is the D27 read). Returns one axes.
    """
    _require_columns(sweep, ("top_k", "C", metric), "plot_tuning_curve")
    if sweep.empty:
        raise VizError("plot_tuning_curve: the sweep table is empty")
    fig = Figure(figsize=(6.5, 4.5), constrained_layout=True)
    ax = fig.add_subplot()
    top_k = sweep["top_k"].to_numpy(dtype=float)
    if np.isnan(top_k).any():
        # The runner stores the all-features point as P; a NaN/None here means
        # a hand-built table — resolve it the same way if P is known.
        if n_features is None:
            raise VizError("plot_tuning_curve: sweep has NaN top_k (all features) and "
                           "n_features was not given to resolve it")
        top_k = np.where(np.isnan(top_k), float(n_features), top_k)
    Cs = sorted(sweep["C"].unique())
    for k, C in enumerate(Cs):
        sel = (sweep["C"] == C).to_numpy()
        order = np.argsort(top_k[sel])
        ax.plot(top_k[sel][order], sweep[metric].to_numpy(dtype=float)[sel][order],
                marker="o", markersize=4, linewidth=1.3, color=_LINE_C[k % len(_LINE_C)],
                label=f"C = {C:g}")
    ax.set_xscale("log")
    ticks = sorted(set(top_k.tolist()))
    labels = [f"all ({int(t)})" if n_features is not None and int(t) == int(n_features)
              else f"{int(t)}" for t in ticks]
    ax.set_xticks(ticks, labels, rotation=45, ha="right", fontsize=8)
    ax.minorticks_off()
    ax.axhline(CHANCE_BAC, color="#8c8c8c", linestyle="--", linewidth=1, label="chance (0.5)")
    if nested_pooled is not None:
        if metric not in nested_pooled:
            raise VizError(f"plot_tuning_curve: nested_pooled lacks {metric!r}")
        nested = manifest_float(nested_pooled[metric])
        ax.axhline(nested, color="#000000", linewidth=1.5,
                   label=f"nested CV (honest) {metric.upper()} = {nested:.3f}")
    if nested_folds is not None:
        _require_columns(nested_folds, ("chosen_top_k", "chosen_C"), "plot_tuning_curve")
        counts = nested_folds.groupby(["chosen_top_k", "chosen_C"]).size()
        for (tk, C), n in counts.items():
            row = sweep[(sweep["C"] == C) & (top_k == float(tk))]
            y = float(row[metric].iloc[0]) if len(row) else CHANCE_BAC
            ax.annotate(f"×{int(n)}", (float(tk), y), textcoords="offset points",
                        xytext=(4, 6), fontsize=8, color="#000000")
        ax.plot([], [], " ", label=f"×n = folds choosing (top_k, C), of {len(nested_folds)}")
    ax.set_xlabel("top_k (features kept by the in-fold reliability filter)")
    ax.set_ylabel(f"pooled out-of-fold {metric.upper()} (sweep — optimistic)")
    ax.set_ylim(0, 1.05)
    ax.set_title(title or "Tuning curve (D27)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    return fig


# --- 5. paired contrasts (two directed effects per row) --------------------------

@dataclass(frozen=True)
class PairedRow:
    """One row of :func:`plot_paired_contrasts`: two estimates with their CIs and a tier.

    ``x1`` / ``lo1`` / ``hi1`` are the first series' point estimate and CI bounds,
    ``x2`` / ``lo2`` / ``hi2`` the second's; ``tier`` is the row's significance
    tier (``'none'`` / ``'fdr'`` / ``'fwer'``, drawn as ``''`` / ``*`` / ``**``
    after the label). All values may be NaN (the row is then drawn empty with a
    note) but a non-finite *label* is not allowed.
    """

    label: str
    x1: float
    lo1: float
    hi1: float
    x2: float
    lo2: float
    hi2: float
    tier: str = "none"


def plot_paired_contrasts(rows: Sequence[PairedRow], *, series_labels: Sequence[str] = ("1", "2"),
                          xlabel: str = "mean difference", title: str | None = None,
                          subtitle: str | None = None, alpha: float = SIGNIFICANCE_ALPHA) -> Figure:
    """One row per item, two dots with horizontal 95% CI bars each, a zero line.

    The generic half of the ``direction_pairs`` figure (D30 (8)): the adapter
    assembles a :class:`PairedRow` per ROI pair — the *directed* contrast of
    ``a->b`` and of ``b->a`` — and this draws them so the eye can tell whether
    ``a->b`` rose, ``b->a`` fell, or both, which no single asymmetry number can
    say. Rows are drawn in the order given (sort before calling). The two series
    use distinct markers and colours; ``series_labels`` name them in the legend.
    A row's tier stars (``*`` FDR, ``**`` FWER) are appended to its label.
    Returns a figure with one axes.
    """
    if not rows:
        raise VizError("plot_paired_contrasts: no rows to draw")
    if len(series_labels) != 2:
        raise VizError(f"plot_paired_contrasts: series_labels must have 2 entries, got {len(series_labels)}")
    bad = [r.label for r in rows if r.tier not in TIER_STARS]
    if bad:
        raise VizError(f"plot_paired_contrasts: unknown tier on row(s) {bad[:5]}; tiers are {list(TIER_STARS)}")
    n = len(rows)
    longest = max(len(r.label) for r in rows) + 3                  # + tier stars
    width = float(np.clip(5.5 + 0.075 * longest, 7.0, 14.0))       # room for the labels on the left
    fig = Figure(figsize=(width, 0.32 * max(n, 4) + 1.8), constrained_layout=True)
    ax = fig.add_subplot()
    y = np.arange(n, dtype=float)
    offsets = (-0.17, 0.17)
    for k, (colour, marker, name, off) in enumerate(zip(PAIRED_COLOURS, PAIRED_MARKERS, series_labels, offsets)):
        x = np.array([(r.x1, r.lo1, r.hi1) if k == 0 else (r.x2, r.lo2, r.hi2) for r in rows], dtype=float)
        est, lo, hi = x[:, 0], x[:, 1], x[:, 2]
        ok = np.isfinite(est)
        err = np.vstack([est - lo, hi - est])
        err = np.where(np.isfinite(err) & (err >= 0), err, 0.0)
        ax.errorbar(est[ok], y[ok] + off, xerr=err[:, ok], fmt=marker, color=colour, ecolor=colour,
                    markersize=5, elinewidth=1.2, capsize=2.5, linestyle="none", label=name, zorder=3)
    missing = [k for k, r in enumerate(rows) if not (np.isfinite(r.x1) or np.isfinite(r.x2))]
    for k in missing:
        ax.text(0, y[k], "NaN", va="center", ha="center", fontsize=8, color="#555555")
    ax.axvline(0, color="#000000", linewidth=0.8, zorder=1)
    ax.set_yticks(y, [f"{r.label} {TIER_STARS[r.tier]}".rstrip() for r in rows], fontsize=8)
    ax.set_ylim(n - 0.5, -0.5)                                     # first row on top
    ax.grid(axis="y", color="#eeeeee", linewidth=0.6, zorder=0)
    ax.set_xlabel(xlabel)
    fig.legend(fontsize=8, frameon=False, loc="outside right upper")
    head = title or "Paired contrasts"
    stars = f"* FDR < {alpha:g}, ** FWER < {alpha:g} (the row's tier)"
    ax.set_title(head + (f"\n{subtitle}" if subtitle else "") + f"\n{stars}", fontsize=10)
    return fig


# --- 6. PLSC design scores / LV correlations -------------------------------------

def plot_design_scores(design: pd.DataFrame, lvs: pd.DataFrame, *, mode: str, lv: int = 1,
                       title: str | None = None) -> Figure:
    """Bars with bootstrap CIs for one PLSC latent variable (the ``design_`` table).

    ``mode="task"``: one bar per condition, the **design score** (per-condition
    mean brain score minus the grand mean of those means) with its percentile CI.
    ``mode="behavioural"``: one bar per (stratum, Y column), the **LV
    correlation** corr(brain score, Y) with its CI; the axis is fixed to [−1, 1].
    The title carries the LV's singular value, % covariance and ``p_perm`` from
    the ``lvs_`` table.

    The CI is **not** a significance test: the saliences were fitted to the same
    data, so the design-score CI excludes zero even under the null (analyses.md,
    PLS correlation cautions). The test of the LV is ``p_perm``; the figure says
    so under the title. A NaN design score / LV correlation is drawn as no bar
    and labelled "NaN", never as a zero-height bar.
    Returns a figure with one axes.
    """
    if mode not in ("task", "behavioural"):
        raise VizError(f"plot_design_scores: mode must be 'task' or 'behavioural', got {mode!r}")
    value = "design_score" if mode == "task" else "lv_corr"
    keys = ("condition",) if mode == "task" else ("stratum", "y_column")
    _require_columns(design, ("lv", value, "ci_lo", "ci_hi", *keys), "plot_design_scores")
    _require_columns(lvs, ("lv", "singular_value", "pct_covariance", "p_perm"), "plot_design_scores")
    rows = design[design["lv"].astype(int) == int(lv)]
    info = lvs[lvs["lv"].astype(int) == int(lv)]
    if rows.empty or info.empty:
        raise VizError(f"plot_design_scores: LV {lv} is not in the tables "
                       f"(LVs present: {sorted(lvs['lv'].astype(int))})")
    labels = [" · ".join(str(r[k]) for k in keys) for _, r in rows.iterrows()]
    vals = rows[value].to_numpy(dtype=float)
    lo, hi = rows["ci_lo"].to_numpy(dtype=float), rows["ci_hi"].to_numpy(dtype=float)
    fig = Figure(figsize=(max(5.5, 1.1 * len(labels) + 2.0), 4.4), constrained_layout=True)
    ax = fig.add_subplot()
    x = np.arange(len(labels))
    ok = np.isfinite(vals)
    colours = [PAIRED_COLOURS[1] if v > 0 else PAIRED_COLOURS[0] for v in np.nan_to_num(vals)]
    ax.bar(x, np.nan_to_num(vals), color=colours, edgecolor="none", width=0.6)
    err = np.vstack([vals - lo, hi - vals])
    err = np.where(np.isfinite(err) & (err >= 0), err, 0.0)
    if ok.any():
        ax.errorbar(x[ok], vals[ok], yerr=err[:, ok], fmt="none", ecolor="#000000", elinewidth=1.2, capsize=4)
    for k in np.flatnonzero(~ok):                       # R147: a NaN value is labelled, not a zero bar
        ax.text(x[k], 0, "NaN", va="bottom", ha="center", fontsize=8, color="#555555")
    ax.axhline(0, color="#000000", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=30 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")
    if mode == "behavioural":
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("LV correlation  corr(brain score, Y)")
    else:
        ax.set_ylabel("design score (centred mean brain score)")
    r = info.iloc[0]
    p = float(r["p_perm"])
    ci_note = "bootstrap percentile CI"
    head = (f"LV{int(lv)}: s = {float(r['singular_value']):.4g}, "
            f"{float(r['pct_covariance']):.1f}% covariance\np_perm = "
            + (f"{p:.3g}" if np.isfinite(p) else "n/a") + f", {ci_note}"
            + "\nthe CI is not a test (it excludes 0 even under the null); the test is p_perm")
    ax.set_title((title + "\n" if title else "") + head, fontsize=9)
    if not np.isfinite(lo).any():
        _note(ax, "no bootstrap CIs (n_bootstraps = 0)")
    return fig


# --- 7. cross-validated regression: R² over repeats, predicted vs observed -------

def _cv_outcomes(cv_summary: pd.DataFrame, what: str) -> list[str]:
    outcomes = [str(o) for o in cv_summary["outcome"]]
    if not outcomes:
        raise VizError(f"{what}: cv_summary has no outcome rows")
    return outcomes


def plot_cv_r2(cv_metrics: pd.DataFrame, cv_summary: pd.DataFrame, *, title: str | None = None,
               seed: int = 0) -> Figure:
    """Strip of each repeat's out-of-fold ``r2``, one column per outcome, against 0 (results format §3.13).

    ``cv_metrics`` has one row per (outcome, repeat); ``cv_summary`` one per outcome, in
    the run's outcome order. The bar is the mean over repeats (``r2_mean``, the test
    statistic) with its ``p_perm``; the dashed line at 0 is "no better than predicting
    the training mean". NaN repeats are dropped and counted. Returns a figure with one axes.
    """
    _require_columns(cv_metrics, ("outcome", "r2"), "plot_cv_r2")
    _require_columns(cv_summary, ("outcome", "r2_mean", "p_perm"), "plot_cv_r2")
    outcomes = _cv_outcomes(cv_summary, "plot_cv_r2")
    summary = cv_summary.set_index(cv_summary["outcome"].astype(str))
    rng = np.random.default_rng(seed)
    fig = Figure(figsize=(max(4.5, 1.5 * len(outcomes) + 3.0), 4.5), constrained_layout=True)
    ax = fig.add_subplot()
    for k, out in enumerate(outcomes):
        vals = cv_metrics.loc[cv_metrics["outcome"].astype(str) == out, "r2"].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        ax.scatter(k + rng.uniform(-0.15, 0.15, size=finite.size), finite, s=22, alpha=0.7, color="#0072B2",
                   edgecolors="none", label="one repeat (pooled over its outer folds)" if k == 0 else None, zorder=3)
        mean, p = float(summary.loc[out, "r2_mean"]), float(summary.loc[out, "p_perm"])
        ax.hlines(mean, k - 0.3, k + 0.3, color=POOLED_COLOUR, linewidth=2.5,
                  label="mean over repeats (the statistic)" if k == 0 else None, zorder=4)
        ax.text(k + 0.32, mean, f"{mean:.3f}\np = {p:.3g}", va="center", fontsize=8, color=POOLED_COLOUR)
        if finite.size < vals.size:
            ax.text(k, -0.06, f"{vals.size - finite.size} NaN repeat(s) dropped", ha="center", fontsize=7,
                    color="#555555", transform=ax.get_xaxis_transform())
    ax.axhline(0.0, color="#8c8c8c", linestyle="--", linewidth=1, label="0 = predicting the training mean")
    ax.set_xticks(range(len(outcomes)), outcomes)
    ax.set_xlim(-0.6, len(outcomes) - 0.1)
    ax.set_ylabel("out-of-fold R²")
    ax.set_title(title or "Cross-validated R² per repeat")
    ax.legend(fontsize=8, frameon=False, loc="best")
    return fig


def plot_predicted_observed(predictions: pd.DataFrame, cv_summary: pd.DataFrame, *,
                            title: str | None = None) -> Figure:
    """Out-of-fold ``y_pred`` against ``y_target``, one panel per outcome, with the identity line.

    Pooled over the repeats: every person appears once per repeat (faint points). Each
    panel's title carries the outcome's ``r_mean`` and ``r2_mean`` from ``cv_summary`` (the
    reported statistics, means over repeats; nothing is recomputed). An outcome with no
    finite prediction gets a note. ``predictions`` is person-level (results format §3.13):
    the figure belongs in the run's own results folder. Returns a figure with one axes per
    outcome.
    """
    _require_columns(predictions, ("outcome", "y_target", "y_pred"), "plot_predicted_observed")
    _require_columns(cv_summary, ("outcome", "n_repeats", "r_mean", "r2_mean"), "plot_predicted_observed")
    outcomes = _cv_outcomes(cv_summary, "plot_predicted_observed")
    summary = cv_summary.set_index(cv_summary["outcome"].astype(str))
    fig = Figure(figsize=(4.4 * len(outcomes), 4.6), constrained_layout=True)
    axes = fig.subplots(1, len(outcomes), squeeze=False)[0]
    for ax, out in zip(axes, outcomes):
        rows = predictions[predictions["outcome"].astype(str) == out]
        y, yhat = rows["y_target"].to_numpy(dtype=float), rows["y_pred"].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(yhat)
        n_rep = int(summary.loc[out, "n_repeats"])
        if not ok.any():
            _note(ax, "no finite out-of-fold prediction for this outcome")
        else:
            ax.scatter(y[ok], yhat[ok], s=12, alpha=0.7 if n_rep == 1 else 0.35, color="#0072B2",
                       edgecolors="none", zorder=3)
            lo, hi = float(min(y[ok].min(), yhat[ok].min())), float(max(y[ok].max(), yhat[ok].max()))
            pad = 0.05 * (hi - lo or 1.0)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#000000", linestyle=":", linewidth=1.2,
                    label="identity (y_pred = y_target)")
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal", adjustable="box")
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        r, r2 = float(summary.loc[out, "r_mean"]), float(summary.loc[out, "r2_mean"])
        ax.set_title(f"{out}: r = {r:.3f}, R² = {r2:.3f}\n(means over {n_rep} repeat(s); points pooled)",
                     fontsize=10)
        ax.set_xlabel("y_target (observed)")
        ax.set_ylabel("y_pred (out of fold)")
    if title:
        fig.suptitle(title)
    return fig
