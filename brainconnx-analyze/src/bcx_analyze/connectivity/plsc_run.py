"""PLS correlation — the connectivity runner (results format §3.10, ``analysis="plsc"``).

Mirrors :mod:`~bcx_analyze.connectivity.massuniv_run`: assemble each feature block
into an :class:`~bcx_analyze.core.dataset.AnalysisDataset`, residualise covariates
once, run the generic core (:func:`~bcx_analyze.core.plsc.task_pls` /
:func:`~bcx_analyze.core.plsc.behavioural_pls`), echo ``feature_meta`` and the
per-feature ``reliability_icc_c`` into the tables (D23, D25), and write ③. Each
block is its own PLSC (D14: never pooled — FC, EC off-diagonal and
self-connections are separate analyses). No cross-validation: PLSC is
inferential / descriptive (design note D2).

**Task mode** — ``run_plsc(bundle_0, bundle_1, ...)`` stacks the two folders
with :func:`~bcx_analyze.connectivity.features.assemble_two_group`, so the paired
design (same subjects in both folders) and the unpaired one (e.g. two clusters
from :func:`~bcx_analyze.connectivity.outcome.split_by_outcome`) both fall out.
Condition codes are 0 = the first folder, 1 = the second, so **LV1 positive =
higher in the second folder** (the core's sign rule). Covariates (D6) are residualised
exactly as mass-univariate does it (hard error on a missing value).

**Behavioural mode** — ``X`` is ONE set of rows per subject:

- ``bundle_1=None``: the single bundle (one session, or one single-cohort
  folder); ``behav_x`` may be omitted or name ``folder_labels[0]``;
- two bundles and ``behav_x=<folder label>``: that folder alone (e.g. the drug
  session: ``behav_x="drug"``);
- two **paired** bundles and ``behav_x="difference"``: second − first folder
  per subject. Covariates are residualised on the stacked two-session sample
  first (as mass-univariate would), then differenced; ``Y`` is read from the
  **second** folder's rows of a condition-keyed table (e.g. a questionnaire rated
  after the second session). A covariate equal across each subject's two
  sessions (age, sex) cancels exactly in the difference, so the difference is
  **not** adjusted for it: such covariates raise a
  :class:`DifferenceCovariateWarning` and are listed in the manifest
  (``covariates_cancelled_by_difference``; review row R133).

``Y`` = ``settings.y_columns`` of ``subject_table`` (interface ① §1.8: a
condition-keyed table is matched on (subject, the X folder's label); integer ids
auto-match). **Listwise drop (Option B, §1.10 precedent):** a subject with no
table row, a missing ``Y`` value, or a missing covariate is dropped, and the drop
is echoed per block in the manifest (``per_block.<block>.dropped``). **D3:** a
clustered table's sidecar-barred columns are refused as ``Y`` — behavioural PLS
on the variables that defined the clusters is circular, so point
``subject_table`` at the UNclustered table (or one with no sidecar).

**FC dedupe.** The ``fc`` block carries both directions of every pair (each
value twice). Duplicated columns leave p, BSR and % covariance unchanged but
scale the singular value and the brain / design scores by √2, so for PLSC the
``fc`` block keeps one column per unordered pair — ``a->b`` with ``a`` before
``b`` in ``roi_names``, renamed ``a<>b`` with pair-block ``feature_meta`` (D15
convention) — after checking the two directions agree (hard error if not). EC
blocks are directed and are left alone.

**Reliability** (``reliability_icc_c``) is
:func:`~bcx_analyze.core.reliability.per_condition_reliability` (icc_c, per
condition, averaged — D8 / D25) over the rows the PLSC analysed (both sessions
for ``difference``); NaN when the block has no split halves.

**Components and motion (D32).** ``settings.components`` (check-boxes
``ec_offdiag`` / ``ec_self`` / ``fc``) picks the blocks via
:func:`~bcx_analyze.connectivity.components.resolve_blocks` (grouped from
``bundle_0``; on a grouped bundle the self component is ``ec_self_group``);
``None`` keeps the ``blocks`` behaviour (default ``DEFAULT_BLOCKS``).
``settings.motion_covariate`` names the motion column (also in
``covariates``); unset → one :class:`~bcx_analyze.connectivity.covariates.MotionWarning`
per run and ``motion_adjusted: false`` in the manifest. Never a gate.
``settings.fc_ec_comparison`` (the fourth check-box) replays the written artifact
through :func:`~bcx_analyze.connectivity.compare_run.compare_fc_ec` into
``<run>/fc_ec_comparison/``; it needs the ``ec_offdiag`` and ``fc`` blocks (③ §3.11).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity._common import default_run_id, reliability, table_name
from bcx_analyze.connectivity.bundle import RoiSetBundle
from bcx_analyze.connectivity.compare_run import compare_fc_ec, require_fc_ec_blocks
from bcx_analyze.connectivity.components import (
    component_of,
    is_grouped_bundle,
    resolve_blocks,
    run_echo,
)
from bcx_analyze.connectivity.covariates import (
    adjust_for_covariates,
    align_table,
    check_covariate_args,
    check_motion,
)
from bcx_analyze.connectivity.features import (
    DEFAULT_FOLDER_LABELS,
    SEP,
    assemble_one_group,
    assemble_two_group,
    check_block_names,
    pair_id,
    roi_pairs,
    symmetry_stats,
    symmetry_summary,
)
from bcx_analyze.core.confounds import residualize
from bcx_analyze.core.dataset import AnalysisDataset, subset_dataset
from bcx_analyze.core.massuniv import detect_design, paired_class_arrays
from bcx_analyze.core.plsc import PlscError, PlscResult, behavioural_pls, task_pls
from bcx_analyze.core.results import PLSC_ANALYSIS, PlscBlockResults, Results, read_results, write_results

ANALYSIS = PLSC_ANALYSIS
MODES = ("task", "behavioural")
DIFFERENCE = "difference"
DEFAULT_BLOCKS = ("ec_offdiag", "ec_self", "fc")
DEDUPE_BLOCKS = ("fc",)          # symmetric blocks carried as both directions → one column per pair
DEDUPE_RTOL = 1e-6               # |a->b − b->a| ≤ rtol · max(1, max|X|), else a hard error
CONFOUND_ADJUSTMENT = "ols_residualization_pre_test"
TOL_RULE = "keep LV if s > tol * s_max, tol = max(M.shape) * machine eps (numpy matrix_rank rule)"
SIGN_CONVENTION = {
    "task": "each LV flipped so the LAST condition's design salience is > 0; conditions are "
            "(first folder, second folder), so a positive salience / BSR = higher in the second folder",
    "behavioural": "each LV flipped so its behaviour saliences sum to > 0; a positive salience / "
                   "BSR = the feature rises with the Y columns' weighted sum",
}


class DifferenceCovariateWarning(UserWarning):
    """``behav_x="difference"``: a covariate constant within every subject cancels in
    the second − first difference, so the difference is not adjusted for it (R133)."""


@dataclass(frozen=True)
class PlscSettings:
    """The frozen knobs for a PLSC run (echoed to the manifest)."""

    mode: str = "task"                                  # "task" | "behavioural"
    blocks: tuple[str, ...] | None = None              # None → DEFAULT_BLOCKS, or from components (D32)
    n_permutations: int = 2000
    n_bootstraps: int = 2000
    ci: float = 0.95
    seed: int = 0
    covariates: tuple[str, ...] = ()                    # D6: residualised once, before the SVD
    y_columns: tuple[str, ...] = ()                     # behavioural: columns of subject_table
    behav_x: str | None = None                          # behavioural: a folder label or "difference"
    components: tuple[str, ...] | None = None           # D32 check-boxes: ec_offdiag / ec_self / fc
    motion_covariate: str | None = None                 # D32: must also be in covariates; unset → MotionWarning
    fc_ec_comparison: bool = False                      # D32 fourth check-box: replay EC vs FC after the run


@dataclass
class PlscData:
    """One block exactly as the PLSC sees it (after dedupe, drop and residualisation)."""

    block: str
    dataset: AnalysisDataset          # X, groups (subject ids), sample_meta (subject_id, source_folder)
    design: str                       # "paired" | "unpaired" | "single" | "difference"
    reliability: pd.Series            # reliability_icc_c, indexed by feature_id
    report: dict                      # ExclusionReport echo
    Y: np.ndarray | None = None       # behavioural [n, Q]
    dropped: dict = field(default_factory=dict)
    fc_deduplicated: bool = False
    cancelled_covariates: list = field(default_factory=list)   # difference: constant within subject (R133)


def run_plsc(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle | None,
    roi_set_label: str,
    *,
    settings: PlscSettings | None = None,
    results_root: str | Path,
    run_id: str | None = None,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
    covariates_table=None,
    subject_table=None,
) -> Results:
    """Run PLSC over ``settings.blocks`` and write interface ③ (see the module docstring).

    ``covariates_table`` (DataFrame or CSV path, §1.8) must be given iff
    ``settings.covariates`` is non-empty; ``subject_table`` holds the behavioural
    ``Y`` columns (it may be the same file). Returns the artifact read back from
    disk.
    """
    settings = settings or PlscSettings()
    block_names = resolve_blocks(settings.blocks, settings.components,
                                 grouped=is_grouped_bundle(bundle_0), default=DEFAULT_BLOCKS)
    _check_settings(settings, block_names, bundle_1, folder_labels, covariates_table, subject_table)
    if settings.fc_ec_comparison:
        require_fc_ec_blocks(block_names, settings.components)
    run_id = run_id or default_run_id("plsc")
    motion = check_motion(settings.motion_covariate, settings.covariates,
                          analysis=ANALYSIS, run_id=run_id)

    blocks: dict[str, PlscBlockResults] = {}
    per_block: dict[str, dict] = {}
    exclusion: dict[str, dict] = {}
    designs: set[str] = set()
    cancelled: set[str] = set()
    for block in block_names:
        t0 = time.perf_counter()
        data = plsc_dataset(
            bundle_0, bundle_1, block, settings=settings, folder_labels=folder_labels,
            covariates_table=covariates_table, subject_table=subject_table,
        )
        designs.add(data.design)
        cancelled.update(data.cancelled_covariates)
        try:
            res = _run_core(data, settings)
        except PlscError as err:
            raise PlscError(f"block {block!r}: {err}") from err
        blocks[block] = _tables(data, res, settings, folder_labels)
        per_block[block] = {
            "n_rows": int(data.dataset.n_samples),
            "n_subjects": int(pd.unique(data.dataset.groups).size),
            "n_features": int(data.dataset.n_features),
            "n_lvs": res.n_lvs,
            "tol": res.tol,
            "n_boot_redrawn": res.n_boot_redrawn,
            "fc_deduplicated": data.fc_deduplicated,
            "dropped": data.dropped,
            "runtime_s": round(time.perf_counter() - t0, 2),
            "component": component_of(block),
        }
        if data.reliability.attrs.get("reliability_note"):         # R113: one condition gave no ICC
            per_block[block]["reliability_note"] = data.reliability.attrs["reliability_note"]
        exclusion[block] = data.report

    if len(designs) != 1:
        raise ValueError(f"blocks disagree on design {sorted(designs)}; all blocks of one run "
                         "must share a paired/unpaired structure")
    cancelled_list = _cancelled_echo(settings, cancelled)
    if cancelled_list:
        warnings.warn(
            f"behav_x={DIFFERENCE!r}: covariate(s) {cancelled_list} are equal across each subject's two "
            "sessions, so they cancel exactly in the second − first difference: the difference is NOT "
            "adjusted for them (only the covariates that vary between sessions adjust it). Listed in the "
            "manifest as covariates_cancelled_by_difference (R133).",
            DifferenceCovariateWarning, stacklevel=2,
        )
    manifest = _manifest(
        run_id=run_id, roi_set_label=roi_set_label, design=designs.pop(), settings=settings,
        block_names=block_names, motion=motion,
        per_block=per_block, exclusion=exclusion, bundle_0=bundle_0, bundle_1=bundle_1,
        folder_labels=folder_labels, subject_table=subject_table, cancelled=cancelled_list,
    )
    path = write_results(results_root, run_id, manifest, blocks)
    if settings.fc_ec_comparison:
        compare_fc_ec(path)
    return read_results(path)


# --- the analysed dataset ------------------------------------------------------------

def plsc_dataset(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle | None,
    block: str,
    *,
    settings: PlscSettings,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
    covariates_table=None,
    subject_table=None,
) -> PlscData:
    """The block exactly as :func:`run_plsc` analyses it — public so a caller can
    cross-check against another statistic on the identical ``X`` (e.g. the
    paired t of mass-univariate)."""
    if settings.mode == "task":
        return _task_data(bundle_0, bundle_1, block, settings, folder_labels, covariates_table)
    x_label = _behav_x_label(settings, bundle_1, folder_labels)
    if x_label == DIFFERENCE:
        return _difference_data(bundle_0, bundle_1, block, settings, folder_labels,
                                covariates_table, subject_table)
    bundle = bundle_0 if x_label == folder_labels[0] else bundle_1
    return _single_data(bundle, x_label, block, settings, folder_labels, covariates_table, subject_table)


def _task_data(lo, hi, block, settings, folder_labels, covariates_table) -> PlscData:
    ds, report = assemble_two_group(lo, hi, block, folder_labels=folder_labels)
    design = detect_design(ds.groups, ds.y)
    ds, deduped = _dedupe(block, ds, lo)
    ds = adjust_for_covariates(ds, settings.covariates, covariates_table, folder_labels=folder_labels)
    return PlscData(block=block, dataset=ds, design=design, reliability=reliability(ds),
                    report=asdict(report), fc_deduplicated=deduped)


def _single_data(bundle, x_label, block, settings, folder_labels, covariates_table, subject_table) -> PlscData:
    ds, report = assemble_one_group(bundle, block, label=x_label)
    ds, deduped = _dedupe(block, ds, bundle)
    meta = ds.sample_meta
    Y, y_in = align_table(subject_table, meta, settings.y_columns, folder_labels=folder_labels, role="Y")
    C, c_in = _covariate_values(settings, covariates_table, meta, folder_labels)
    ids = meta["subject_id"].astype(str).to_numpy()
    keep, dropped = _listwise(ids, settings, Y, y_in, C, c_in)
    ds = subset_dataset(ds, np.flatnonzero(keep))
    Y = Y[keep]
    if C is not None:
        ds = replace(ds, confounds=C[keep], X=residualize(ds.X, C[keep]))
    return PlscData(block=block, dataset=ds, design="single", reliability=reliability(ds),
                    report=asdict(report), Y=Y, dropped=dropped, fc_deduplicated=deduped)


def _difference_data(lo, hi, block, settings, folder_labels, covariates_table, subject_table) -> PlscData:
    ds, report = assemble_two_group(lo, hi, block, folder_labels=folder_labels)
    if detect_design(ds.groups, ds.y) != "paired":
        raise ValueError(f"behav_x={DIFFERENCE!r} needs paired bundles (the same subjects in both "
                         f"folders); block {block!r} is unpaired")
    ds, deduped = _dedupe(block, ds, lo)
    _, _, order = paired_class_arrays(ds.X, ds.groups, ds.y)
    order = [str(s) for s in order]

    # Y from the SECOND folder's rows (subject-level tables match on subject_id alone).
    y_meta = pd.DataFrame({"subject_id": order, "source_folder": folder_labels[1]})
    Y, y_in = align_table(subject_table, y_meta, settings.y_columns, folder_labels=folder_labels, role="Y")
    # Covariates per session row; a subject needs both of its rows complete.
    C_rows, c_in_rows = _covariate_values(settings, covariates_table, ds.sample_meta, folder_labels)
    C_subj = c_in_subj = None
    if C_rows is not None:
        row_ids = ds.sample_meta["subject_id"].astype(str).to_numpy()
        pos = {s: k for k, s in enumerate(order)}
        C_subj = np.zeros((len(order), C_rows.shape[1]))
        c_in_subj = np.ones(len(order), dtype=bool)
        for r, sid in enumerate(row_ids):
            k = pos[sid]
            c_in_subj[k] &= bool(c_in_rows[r])
            C_subj[k] += np.where(np.isfinite(C_rows[r]), 0.0, np.nan)   # NaN if any session is NaN
    keep_subj, dropped = _listwise(np.array(order), settings, Y, y_in, C_subj, c_in_subj)
    kept = {s for s, k in zip(order, keep_subj) if k}
    rows = np.flatnonzero([str(s) in kept for s in ds.groups])
    ds = subset_dataset(ds, rows)
    cancelled = []
    if C_rows is not None:
        C = C_rows[rows]
        ds = replace(ds, confounds=C, X=residualize(ds.X, C))       # stacked two-session fit
        cancelled = constant_within_subject(C, ds.groups, settings.covariates)   # cancel in A1 − A0 (R133)
    rel = reliability(ds)                                            # both sessions, as mass-univariate
    A0, A1, sub_order = paired_class_arrays(ds.X, ds.groups, ds.y)
    sub_order = [str(s) for s in sub_order]
    Y = Y[[order.index(s) for s in sub_order]]
    n = len(sub_order)
    diff = AnalysisDataset(
        X=A1 - A0, groups=np.array(sub_order, dtype=object), feature_meta=ds.feature_meta,
        sample_meta=pd.DataFrame({"subject_id": sub_order, "source_folder": DIFFERENCE, "group": 0}),
        task="regression", y=np.zeros(n, dtype=int),
    )
    return PlscData(block=block, dataset=diff, design=DIFFERENCE, reliability=rel,
                    report=asdict(report), Y=Y, dropped=dropped, fc_deduplicated=deduped,
                    cancelled_covariates=cancelled)


def constant_within_subject(C: np.ndarray, groups, names) -> list[str]:
    """The covariate columns of the stacked rows ``C`` that are equal across every
    subject's rows (NaN-aware: a subject's NaN rows are ignored; a column with no
    subject holding two finite values is not reported). Such a covariate is removed
    by residualisation only through its subject-level part, which the second − first
    difference cancels exactly (R133)."""
    frame = pd.DataFrame(np.asarray(C, dtype=float), columns=list(names))
    frame["_subject"] = [str(g) for g in groups]
    grouped = frame.groupby("_subject", sort=False)
    distinct = grouped.nunique(dropna=True)
    finite = grouped.count()
    return [c for c in names if bool((distinct[c] <= 1).all()) and bool((finite[c] >= 2).any())]


def _cancelled_echo(settings, cancelled) -> list[str] | None:
    """The manifest's ``covariates_cancelled_by_difference``: a list (settings order) in
    behavioural difference mode with covariates, else None (not applicable)."""
    if settings.mode != "behavioural" or settings.behav_x != DIFFERENCE or not settings.covariates:
        return None
    return [c for c in settings.covariates if c in cancelled]


def _covariate_values(settings, covariates_table, sample_meta, folder_labels):
    if not settings.covariates:
        return None, None
    return align_table(covariates_table, sample_meta, settings.covariates,
                       folder_labels=folder_labels, role="covariate")


def _listwise(ids, settings, Y, y_in, C, c_in) -> tuple[np.ndarray, dict]:
    """Option-B drop: no table row → a missing Y → a missing covariate (first reason wins;
    a subject missing several columns of one kind is listed under each)."""
    ids = [str(i) for i in ids]
    not_in = ~y_in if c_in is None else (~y_in | ~c_in)
    dropped: dict = {"not_in_table": [i for i, m in zip(ids, not_in) if m],
                     "missing_y": {}, "missing_covariate": {}}
    out = not_in.copy()
    miss_y = ~np.isfinite(Y) & ~not_in[:, None]
    for q, col in enumerate(settings.y_columns):
        hit = [i for i, m in zip(ids, miss_y[:, q]) if m]
        if hit:
            dropped["missing_y"][col] = hit
    out |= miss_y.any(axis=1)
    if C is not None:
        miss_c = ~np.isfinite(C) & ~out[:, None]
        for j, col in enumerate(settings.covariates):
            hit = [i for i, m in zip(ids, miss_c[:, j]) if m]
            if hit:
                dropped["missing_covariate"][col] = hit
        out |= miss_c.any(axis=1)
    dropped["n_dropped"] = int(out.sum())
    dropped["n_retained"] = int((~out).sum())
    return ~out, dropped


# --- FC dedupe ------------------------------------------------------------------------

def _dedupe(block: str, ds: AnalysisDataset, bundle: RoiSetBundle) -> tuple[AnalysisDataset, bool]:
    """Keep one column per unordered pair of a symmetric block (``DEDUPE_BLOCKS``)."""
    if block not in DEDUPE_BLOCKS:
        return ds, False
    return dedupe_symmetric(ds, bundle.meta["roi_names"], what=block), True


def dedupe_symmetric(ds: AnalysisDataset, roi_names, *, what: str = "block") -> AnalysisDataset:
    """``a->b`` / ``b->a`` column pairs → one ``a<>b`` column (``a`` before ``b`` in ``roi_names``).

    Hard error when a direction is missing or the two directions differ beyond
    ``DEDUPE_RTOL`` (a symmetric block that is not symmetric is a data bug).
    ``aux`` channels are sliced the same way. ``feature_meta`` becomes the pair
    blocks' (``roi_source = a``, ``roi_target = b``, ``is_diagonal = False``).
    """
    pos = {fid: k for k, fid in enumerate(ds.feature_ids)}
    pairs = roi_pairs(roi_names)
    ab = [f"{a}{SEP}{b}" for a, b in pairs]
    ba = [f"{b}{SEP}{a}" for a, b in pairs]
    missing = [c for c in ab + ba if c not in pos]
    if missing or len(ab) + len(ba) != ds.n_features:
        raise ValueError(f"{what}: cannot fold into unordered pairs — {len(missing)} direction(s) "
                         f"missing (e.g. {missing[:3]}) or extra columns present "
                         f"({ds.n_features} columns, {len(ab) + len(ba)} expected)")
    i_ab = np.array([pos[c] for c in ab])
    i_ba = np.array([pos[c] for c in ba])
    X = ds.X
    gap = np.abs(X[:, i_ab] - X[:, i_ba])
    scale = max(1.0, float(np.nanmax(np.abs(X)))) if X.size else 1.0
    worst = float(np.nanmax(gap)) if gap.size else 0.0
    if worst > DEDUPE_RTOL * scale:
        k = int(np.nanargmax(gap.max(axis=0)))
        raise ValueError(f"{what}: the two directions of a pair disagree (max |{ab[k]} − {ba[k]}| = "
                         f"{worst:.3g} > {DEDUPE_RTOL:g} × {scale:.3g}); the block is not symmetric, "
                         "so it cannot be deduplicated")
    meta = pd.DataFrame(
        {"roi_source": [a for a, _ in pairs], "roi_target": [b for _, b in pairs], "is_diagonal": False},
        index=pd.Index([pair_id(a, b) for a, b in pairs], name="feature_id"),
    )
    return replace(ds, X=X[:, i_ab], feature_meta=meta, aux={k: v[:, i_ab] for k, v in ds.aux.items()})


# --- core + tables ----------------------------------------------------------------------

def _run_core(data: PlscData, settings: PlscSettings) -> PlscResult:
    ds = data.dataset
    kw = dict(n_perm=settings.n_permutations, n_boot=settings.n_bootstraps,
              ci=settings.ci, seed=settings.seed)
    if settings.mode == "task":
        return task_pls(ds.X, ds.y, ds.groups, **kw)
    return behavioural_pls(ds.X, data.Y, ds.groups, y_columns=list(settings.y_columns), **kw)


def _tables(data: PlscData, res: PlscResult, settings: PlscSettings, folder_labels) -> PlscBlockResults:
    ds = data.dataset
    L, P, n = res.n_lvs, ds.n_features, ds.n_samples
    lv = np.arange(1, L + 1)
    lvs = pd.DataFrame({"lv": lv, "singular_value": res.singular_values,
                        "pct_covariance": res.pct_covariance, "p_perm": res.p_perm})

    fm = ds.feature_meta
    rel = data.reliability.reindex(fm.index).to_numpy(dtype=float)
    saliences = pd.DataFrame({
        "feature_id": np.tile(np.asarray(fm.index, dtype=object), L),
        "lv": np.repeat(lv, P),
        "roi_source": np.tile(fm["roi_source"].to_numpy(), L),
        "roi_target": np.tile(fm["roi_target"].to_numpy(), L),
        "is_diagonal": np.tile(fm["is_diagonal"].to_numpy(dtype=bool), L),
        "salience": res.brain_saliences.T.ravel(),
        "bsr": res.bsr.T.ravel(),
        "boot_se": res.boot_se.T.ravel(),
        "reliability_icc_c": np.tile(rel, L),
    })

    meta = ds.sample_meta
    scores = pd.DataFrame({
        "row": np.tile(np.arange(n), L),
        "subject_id": np.tile(meta["subject_id"].astype(str).to_numpy(), L),
        "condition": np.tile(meta["source_folder"].astype(str).to_numpy(), L),
        "lv": np.repeat(lv, n),
        "brain_score": res.brain_scores.T.ravel(),
    })

    if res.mode == "task":
        labels = [folder_labels[int(c)] for c in res.levels]
        counts = [int((ds.y == c).sum()) for c in res.levels]
        design = pd.DataFrame([
            {"lv": j + 1, "condition": labels[c], "n_rows": counts[c],
             "design_salience": res.design_saliences[c, j], "design_score": res.design_scores[c, j],
             "ci_lo": res.ci_lo[c, j], "ci_hi": res.ci_hi[c, j]}
            for j in range(L) for c in range(len(labels))
        ])
    else:
        stratum = str(meta["source_folder"].iloc[0])
        design = pd.DataFrame([
            {"lv": j + 1, "stratum": stratum, "y_column": col, "n_rows": n,
             "behaviour_salience": res.design_saliences[q, j], "lv_corr": res.lv_corr[q, j],
             "ci_lo": res.ci_lo[q, j], "ci_hi": res.ci_hi[q, j]}
            for j in range(L) for q, col in enumerate(res.y_columns)
        ])

    n_perm = res.null_singular_values.shape[0]
    permnull = pd.DataFrame({
        "perm": np.repeat(np.arange(n_perm), L),
        "lv": np.tile(lv, n_perm),
        "singular_value": res.null_singular_values.ravel(),
    })
    return PlscBlockResults(mode=res.mode, lvs=lvs, saliences=saliences, scores=scores,
                            design=design, permnull=permnull)


# --- manifest + checks ---------------------------------------------------------------------

def _manifest(*, run_id, roi_set_label, design, settings, block_names, motion, per_block, exclusion,
              bundle_0, bundle_1, folder_labels, subject_table, cancelled=None) -> dict:
    if bundle_1 is None:
        symmetry = {folder_labels[0]: symmetry_stats(bundle_0)}
        sources = {folder_labels[0]: dict(bundle_0.meta)}
    else:
        symmetry = symmetry_summary(bundle_0, bundle_1, folder_labels)
        sources = {folder_labels[0]: dict(bundle_0.meta), folder_labels[1]: dict(bundle_1.meta)}
    return {
        "analysis": ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "roi_set_label": roi_set_label,
        "mode": settings.mode,
        "design": design,
        "behav_x": settings.behav_x if settings.mode == "behavioural" else None,
        "folder_labels": list(folder_labels),
        "blocks": list(block_names),
        **run_echo(settings.components, motion),
        "n_permutations": settings.n_permutations,
        "n_bootstraps": settings.n_bootstraps,
        "ci": settings.ci,
        "tol_rule": TOL_RULE,
        "sign_convention": SIGN_CONVENTION[settings.mode],
        "permutation": ("conditions relabelled within subject (paired) / across subjects (unpaired)"
                        if settings.mode == "task" else "Y rows permuted within stratum")
                       + "; permuted singular values Procrustes-rotated onto the observed LVs",
        "bootstrap": "subjects resampled with replacement (a paired subject brings all its rows); "
                     "Procrustes-aligned on the design/behaviour saliences; BSR = V*s / sd_boot",
        "reliability_criterion": "icc_c",
        "covariates": list(settings.covariates),
        "confound_adjustment": CONFOUND_ADJUSTMENT if settings.covariates else None,
        "covariates_cancelled_by_difference": cancelled,
        "fc_ec_comparison": settings.fc_ec_comparison,
        "y_columns": list(settings.y_columns),
        "subject_table": table_name(subject_table),
        "per_block": per_block,
        "exclusion_report": exclusion,
        "ec_symmetry": symmetry,
        "source_bundles": sources,
        "settings_echo": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(settings).items()},
                          "blocks": list(block_names)},
    }


def _check_settings(settings, blocks, bundle_1, folder_labels, covariates_table, subject_table) -> None:
    if settings.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {settings.mode!r}")
    if not blocks:
        raise ValueError("settings.blocks is empty")
    check_block_names(blocks)
    if len(set(blocks)) != len(blocks):
        raise ValueError(f"settings.blocks has duplicates: {blocks}")
    if settings.n_permutations < 0 or settings.n_bootstraps < 0:
        raise ValueError("n_permutations and n_bootstraps must be >= 0")
    check_covariate_args(settings.covariates, covariates_table)
    if settings.mode == "task":
        if bundle_1 is None:
            raise ValueError("task PLS needs two bundles (bundle_1 is None)")
        if settings.y_columns or settings.behav_x is not None or subject_table is not None:
            raise ValueError("y_columns / behav_x / subject_table are behavioural-mode settings; "
                             "task mode takes neither")
        return
    if not settings.y_columns:
        raise ValueError("behavioural PLS needs settings.y_columns")
    if subject_table is None:
        raise ValueError("behavioural PLS needs a subject_table holding the y_columns")
    both = sorted(set(settings.y_columns) & set(settings.covariates))
    if both:
        raise ValueError(f"column(s) {both} are both Y and a covariate")
    _behav_x_label(settings, bundle_1, folder_labels)


def _behav_x_label(settings, bundle_1, folder_labels) -> str:
    bx = settings.behav_x
    if bundle_1 is None:
        if bx not in (None, folder_labels[0]):
            raise ValueError(f"with one bundle, behav_x must be None or {folder_labels[0]!r}, got {bx!r}")
        return folder_labels[0]
    allowed = (*folder_labels, DIFFERENCE)
    if bx not in allowed:
        raise ValueError(f"with two bundles, behav_x must name the X rows: one of {allowed}, got {bx!r}")
    return bx
