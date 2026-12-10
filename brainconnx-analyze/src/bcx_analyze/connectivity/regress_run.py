"""Continuous regression — the connectivity runner (results format §3.12, ``analysis="regression_continuous"``).

Per feature block of ONE bundle (a single cohort, or one session of a
two-folder study), every feature is regressed on a continuous outcome plus
the confounds with the generic core
:func:`~bcx_analyze.core.regression.permutation_regression`:

    connectivity_j = b0 + b · outcome + covariates · g + e     (OLS, the full model)

reporting ``b`` (connectivity units per outcome unit), ``t``, ``df = n − 2 − k``,
the partial correlation ``partial_r`` (the effect size), the parametric ``p_unc``
and **Freedman–Lane** permutation p values (``p_perm``; BH ``p_perm_fdr`` and
max-T ``p_perm_fwer`` within the block). The covariates enter the model — they
are NOT residualised out of ``X`` beforehand as the 2-group runners do, which
would test a semipartial association (design note D33).

- **Input** — ``bundle`` is one :class:`~bcx_analyze.connectivity.bundle.RoiSetBundle`
  (grouped bundles from :func:`~bcx_analyze.connectivity.grouping.group_bundle`
  included: ``ec_within`` / ``fc_within`` / ``ec_self_group``). Paired /
  repeated-subject designs are out of scope in v1 (one row per subject).
- **Outcome** — ``settings.outcome``, one numeric column of ``subject_table``
  (interface ① §1.8). ``label`` is the bundle's folder label: a condition-keyed
  (long) table is matched on (subject, ``label``) — a two-session table with the
  ``drug`` session as X → ``label="drug"``; a subject-level table ignores it. A constant
  outcome, or one with only two values (use the 2-group battery), is refused. A
  clustering sidecar's barred columns are refused as the outcome or a covariate
  (D3), exactly as for PLSC ``Y``.
- **Listwise drop (Option B)**, per block, echoed as ``per_block.<block>.dropped
  = {not_in_table, missing_outcome, missing_covariate: {col: [...]}, n_dropped,
  n_retained}`` (first reason wins, in that order); the ids analysed, in bundle
  order, as ``per_block.<block>.retained`` (older artifacts lack it and
  :func:`retained_subjects` rebuilds them).
- **FC dedupe** — the ``fc`` block carries both directions of each pair; it is
  folded to one ``a<>b`` column per unordered pair
  (:func:`~bcx_analyze.connectivity.plsc_run.dedupe_symmetric`), so BH and max-T
  do not count every FC pair twice. EC blocks are directed and left alone.
- **Reliability** — per-feature ``reliability_icc_c`` over the analysed rows and
  ``disattenuation_ceiling = sqrt(icc_c)`` (D25). The outcome's own reliability
  is not measured; the manifest says so.
- **One schedule** — the permutation schedule is drawn from ``settings.seed`` for
  the retained subject list; blocks retaining the same subjects (the usual case,
  and enforced for family members) are permuted with the identical row orders.
- **Families** — ``settings.families = {name: {block: feature ids | None}}``
  (None = every feature of that block) adds cross-block correction: BH on
  ``p_perm`` over the family's features and max-T over their union
  (``families.parquet`` + ``permnull_family_<name>.parquet``). Every block is
  still corrected on its own as well. Family blocks must be analysed in the run
  and retain the identical subjects in the identical order (hard error).
- **Components / motion / FC–EC comparison (D32)** — as the other runners:
  ``components`` resolves the blocks, ``motion_covariate`` (also in
  ``covariates``; unset → one ``MotionWarning``), ``fc_ec_comparison`` replays
  the artifact through :func:`~bcx_analyze.connectivity.compare_run.compare_fc_ec`.
- **Derived features** — :func:`run_regression_features` writes the same
  artifact for per-subject features a script derives itself (``{block: DataFrame
  indexed by subject id}`` + the same derivation on the split halves for icc_c): the
  same join and listwise drop, model, permutations, families and manifest, plus
  ``derived_features: true`` and the caller's ``definitions``.

Results format §3.12.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity._common import (
    DERIVED_QC_NOTE,
    check_derived_values,
    check_features,
    default_run_id,
    derived_dataset,
    folder_labels,
    jsonable,
    listwise,
    outcome_stats,
    reliability,
    table_name,
)
from bcx_analyze.connectivity.bundle import RoiSetBundle
from bcx_analyze.connectivity.compare_run import compare_fc_ec, require_fc_ec_blocks
from bcx_analyze.connectivity.components import component_of, is_grouped_bundle, resolve_blocks, run_echo
from bcx_analyze.connectivity.covariates import align_table, check_covariate_args, check_motion
from bcx_analyze.connectivity.features import (
    assemble_one_group,
    check_block_names,
    exclusion_field,
    symmetry_stats,
)
from bcx_analyze.connectivity.plsc_run import dedupe_symmetric
from bcx_analyze.core.dataset import AnalysisDataset, subset_dataset
from bcx_analyze.core.regression import (
    RUNNER_SCHEME,
    FamilyMember,
    RegressionError,
    RegressionResult,
    check_schedule,
    draw_schedule,
    family_correction,
    permutation_regression,
)
from bcx_analyze.core.reliability import disattenuation_ceiling
from bcx_analyze.core.results import (
    PERMNULL_COLUMNS,
    REGRESSION_ANALYSIS,
    RegressionBlockResults,
    RegressionFamilies,
    Results,
    read_results,
    write_results,
)

ANALYSIS = REGRESSION_ANALYSIS
METHOD = RUNNER_SCHEME                       # "freedman_lane" — the only scheme the runner uses
DEFAULT_BLOCKS = ("ec_offdiag", "ec_self", "fc")
DEDUPE_BLOCKS = ("fc",)
CONFOUND_ADJUSTMENT = "full_model_ols"
MODEL = ("feature ~ 1 + outcome + covariates (OLS, the full model, per feature); b = connectivity "
         "units per outcome unit; partial_r = t / sqrt(t^2 + df), df = n - 2 - k")
PERMUTATION = ("Freedman-Lane: the residuals of feature ~ 1 + covariates are permuted by row, ONE row "
               "order per permutation shared by every feature (and every block retaining the same "
               "subjects), the full model refitted; two-sided on |t|; p = (1 + #{|t*| >= |t|}) / "
               "(n_perm + 1)")
OUTCOME_RELIABILITY = "not measured"
OUTCOME_RELIABILITY_NOTE = ("The outcome's own reliability is not measured here: disattenuation_ceiling = "
                            "sqrt(reliability_icc_c) bounds the connectivity side only, so the true "
                            "attenuation of partial_r is larger by a further factor sqrt(outcome reliability).")


@dataclass(frozen=True)
class RegressionSettings:
    """The frozen knobs for a continuous-regression run (echoed to the manifest)."""

    outcome: str = ""                                   # one numeric column of subject_table
    blocks: tuple[str, ...] | None = None              # None → DEFAULT_BLOCKS, or from components (D32)
    components: tuple[str, ...] | None = None           # D32 check-boxes: ec_offdiag / ec_self / fc
    covariates: tuple[str, ...] = ()                    # confounds, in the model (never pre-residualised)
    motion_covariate: str | None = None                 # D32: must also be in covariates; unset → MotionWarning
    n_permutations: int = 10000
    seed: int = 0
    families: Mapping | None = None                     # {name: {block: tuple of feature ids | None}}
    fc_ec_comparison: bool = False                      # D32 fourth check-box
    fdr_alpha: float = 0.05                             # echoed; the report-time threshold


@dataclass
class RegressionData:
    """One block exactly as the regression sees it (after dedupe and the listwise drop)."""

    block: str
    dataset: AnalysisDataset          # X, groups (subject ids), feature_meta, aux halves; y = 0 (one stratum)
    x: np.ndarray                     # [n] the outcome on the retained rows
    Z: np.ndarray | None              # [n, k] the covariates, or None
    reliability: pd.Series            # reliability_icc_c by feature_id
    report: dict                      # ExclusionReport echo
    dropped: dict = field(default_factory=dict)
    fc_deduplicated: bool = False
    outcome_stats: dict = field(default_factory=dict)

    @property
    def subject_ids(self) -> list[str]:
        return [str(s) for s in self.dataset.groups]


def run_regression(
    bundle: RoiSetBundle,
    roi_set_label: str,
    *,
    settings: RegressionSettings,
    results_root: str | Path,
    run_id: str | None = None,
    label: str = "cohort",
    subject_table,
    covariates_table=None,
) -> Results:
    """Run the continuous regression over the resolved blocks and write interface ③ (module docstring).

    ``covariates_table`` (DataFrame or CSV path, §1.8) must be given iff
    ``settings.covariates`` is non-empty; it may be the same file as
    ``subject_table``. Returns the artifact read back from disk.
    """
    if not isinstance(bundle, RoiSetBundle):
        raise TypeError(f"run_regression takes ONE RoiSetBundle (a single cohort or one session), got "
                        f"{type(bundle).__name__}; paired / two-folder designs are out of scope in v1")
    block_names = resolve_blocks(settings.blocks, settings.components,
                                 grouped=is_grouped_bundle(bundle), default=DEFAULT_BLOCKS)
    _check_blocks(block_names)
    _check_settings(settings, label, subject_table, covariates_table)
    if settings.fc_ec_comparison:
        require_fc_ec_blocks(block_names, settings.components)
    families = _family_blocks(settings.families, block_names)
    run_id = run_id or default_run_id("g1")
    motion = check_motion(settings.motion_covariate, settings.covariates, analysis=ANALYSIS, run_id=run_id)

    data: dict[str, RegressionData] = {}
    build_s: dict[str, float] = {}
    for block in block_names:
        t0 = time.perf_counter()
        data[block] = regression_dataset(bundle, block, settings=settings, label=label,
                                         subject_table=subject_table, covariates_table=covariates_table)
        build_s[block] = time.perf_counter() - t0
    fam_ids = _family_feature_ids(families, data)
    results, tables, per_block, n_schedules = _fit_blocks(
        data, block_names, settings, fam_ids, build_s, component={b: component_of(b) for b in block_names})

    fam_out = _families(fam_ids, data, results) if fam_ids else None
    manifest = _manifest(run_id=run_id, roi_set_label=roi_set_label, label=label, settings=settings,
                         block_names=block_names, motion=motion, per_block=per_block, data=data,
                         fam_ids=fam_ids, fam_out=fam_out, n_schedules=n_schedules, bundle=bundle,
                         subject_table=subject_table, covariates_table=covariates_table)
    path = write_results(results_root, run_id, manifest, tables, families=fam_out)
    if settings.fc_ec_comparison:
        compare_fc_ec(path)
    return read_results(path)


def _fit_blocks(data: dict[str, RegressionData], block_names, settings: RegressionSettings, fam_ids,
                build_s: dict[str, float], *, component: Mapping, schedule: np.ndarray | None = None):
    """The model + Freedman–Lane permutations per block → ``(results, tables, per_block, n_schedules)``.

    Without ``schedule`` one is drawn from ``settings.seed`` per distinct retained subject
    list; a supplied ``schedule`` is used for every block (the caller checked that they
    all retain the identical subjects).
    """
    schedules: dict[tuple, np.ndarray] = {}
    results: dict[str, RegressionResult] = {}
    tables: dict[str, RegressionBlockResults] = {}
    per_block: dict[str, dict] = {}
    for block in block_names:
        d = data[block]
        t0 = time.perf_counter()
        key = tuple(d.subject_ids)
        if key not in schedules:
            schedules[key] = (draw_schedule(len(key), settings.n_permutations, settings.seed)
                              if schedule is None else schedule)
        subsets = {fam: _positions(d, ids) for fam, by_block in fam_ids.items()
                   for b, ids in by_block.items() if b == block}
        try:
            res = permutation_regression(
                d.dataset.X, d.x, d.Z, schedule=schedules[key], subsets=subsets, groups=d.dataset.groups,
                x_name=settings.outcome, z_names=settings.covariates or None,
            )
        except RegressionError as err:
            raise RegressionError(f"block {block!r}: {err}") from err
        results[block] = res
        tables[block] = _tables(d, res)
        per_block[block] = {
            "n_subjects": res.n,
            "n_samples": res.n,
            "n_features": int(d.dataset.n_features),
            "n_confounds": res.n_confounds,
            "df": res.df,
            "n_degenerate": int(res.degenerate.sum()),
            "fc_deduplicated": d.fc_deduplicated,
            "dropped": d.dropped,
            "retained": d.subject_ids,
            "outcome": d.outcome_stats,
            "schedule_hash": res.schedule_hash,
            "runtime_s": round(build_s[block] + time.perf_counter() - t0, 2),
            "component": component[block],
        }
    return results, tables, per_block, len(schedules)


# --- derived per-subject features ----------------------------------------------------------

DERIVED_NULL_KEYS = ("exclusion_report", "ec_symmetry", "source_bundles")


def run_regression_features(
    features: Mapping[str, pd.DataFrame],
    *,
    halves: Mapping[str, tuple[pd.DataFrame, pd.DataFrame] | None],
    settings: RegressionSettings,
    subject_table,
    definitions: Mapping,
    results_root: str | Path,
    run_id: str | None = None,
    covariates_table=None,
    schedule=None,
    feature_meta: Mapping[str, pd.DataFrame] | None = None,
    label: str = "cohort",
    roi_set_label: str | None = None,
) -> Results:
    """The ③ regression artifact (§3.12) for per-subject features a script DERIVES itself.

    The model, permutations, tables, families and manifest are :func:`run_regression`'s;
    only where the rows come from differs.

    - ``features`` — ``{block: DataFrame}`` indexed by subject id (unique; bundle form),
      one numeric column per derived feature (the column name is the ``feature_id``).
      The rows are the caller's choice — QC inclusion is its job, and the manifest says so.
    - ``halves`` — ``{block: (h1, h2)}``, DataFrames with the block's ids and columns in
      the same order (the same derivation on the split halves), giving the per-feature
      split-half icc_c exactly as the bundle blocks get it. Every block must be a key:
      ``None`` is the explicit "no halves" (icc_c and the ceiling are NaN and
      ``per_block.<block>.reliability`` says so); a missing key is an error.
    - ``definitions`` — free text per block (a string, or ``{feature_id: text}``), echoed
      to the manifest; every block needs one, extra keys (e.g. ``"source"``) are kept.
    - ``feature_meta`` — optional ``{block: DataFrame}`` indexed by feature id with
      ``roi_source`` / ``roi_target`` (and optionally ``is_diagonal``); by default both
      are the feature id and ``is_diagonal`` is False.
    - ``schedule`` — an ``[n_permutations, n]`` row-order array shared with another run
      (e.g. the primaries'); every block must then retain the identical subjects. Unset,
      one is drawn from ``settings.seed`` per retained subject list, as in
      :func:`run_regression`. ``n_permutations`` must equal ``settings.n_permutations``.
    - The subject-table join and the Option B listwise drop are :func:`regression_dataset`'s
      (``per_block.<block>.dropped`` / ``retained`` mean the same). A derived feature must be
      finite and must vary on the retained rows (a constant one is a hard error: a derivation
      that collapses is a bug, not a result).
    - ``settings.blocks`` / ``components`` select bundle blocks and must be unset (the blocks
      are the keys of ``features``); ``fc_ec_comparison`` must be False. Families,
      covariates, motion and the outcome checks are :func:`run_regression`'s.
    - Manifest: §3.12's keys plus ``derived_features: true``, ``definitions`` and
      ``qc_inclusion``; ``exclusion_report``, ``ec_symmetry`` and ``source_bundles`` are null
      (no bundle), ``per_block.<block>.component`` is null and ``fc_deduplicated`` False (no
      dedupe is applied — fold a symmetric feature in the derivation), and ``schedule``
      records whether it was supplied and whether it equals the one ``settings.seed`` draws
      (``seed`` is null when it does not).

    Returns the artifact read back from disk.
    """
    block_names = check_features(features, halves, definitions, feature_meta)
    if settings.blocks is not None or settings.components is not None:
        raise ValueError("settings.blocks / settings.components select bundle blocks; for derived features the "
                         "blocks are the keys of `features` — leave both unset")
    if settings.fc_ec_comparison:
        raise ValueError("fc_ec_comparison replays bundle fc / ec blocks; it does not apply to derived features")
    _check_settings(settings, label, subject_table, covariates_table)
    families = _family_blocks(settings.families, block_names)
    run_id = run_id or default_run_id("g1")
    motion = check_motion(settings.motion_covariate, settings.covariates, analysis=ANALYSIS, run_id=run_id)

    data: dict[str, RegressionData] = {}
    build_s: dict[str, float] = {}
    for block in block_names:
        t0 = time.perf_counter()
        ds = derived_dataset(block, features[block], halves[block], (feature_meta or {}).get(block), label)
        data[block] = _analysed(ds, block, settings=settings, label=label, subject_table=subject_table,
                                covariates_table=covariates_table, report={}, fc_deduplicated=False)
        check_derived_values(data[block])
        build_s[block] = time.perf_counter() - t0
    fam_ids = _family_feature_ids(families, data)
    sched_echo = {"supplied": schedule is not None}
    if schedule is not None:
        schedule = _check_supplied_schedule(schedule, data, block_names, settings)
        drawn = draw_schedule(schedule.shape[1], settings.n_permutations, settings.seed)
        sched_echo["matches_seed"] = bool(np.array_equal(drawn, schedule))
    results, tables, per_block, n_schedules = _fit_blocks(
        data, block_names, settings, fam_ids, build_s, component=dict.fromkeys(block_names), schedule=schedule)
    for block in block_names:
        per_block[block]["reliability"] = ("icc_c from the caller's split halves" if halves[block] is not None
                                           else "not computed (halves=None): reliability_icc_c is NaN")

    fam_out = _families(fam_ids, data, results) if fam_ids else None
    manifest = _manifest(run_id=run_id, roi_set_label=roi_set_label, label=label, settings=settings,
                         block_names=block_names, motion=motion, per_block=per_block, data=data,
                         fam_ids=fam_ids, fam_out=fam_out, n_schedules=n_schedules, bundle=None,
                         subject_table=subject_table, covariates_table=covariates_table)
    manifest["schedule"].update(sched_echo)
    if sched_echo.get("matches_seed") is False:
        manifest["seed"] = manifest["schedule"]["seed"] = None
    manifest.update(jsonable({"derived_features": True, "definitions": dict(definitions),
                               "qc_inclusion": DERIVED_QC_NOTE}))
    path = write_results(results_root, run_id, manifest, tables, families=fam_out)
    return read_results(path)


def _check_supplied_schedule(schedule, data, block_names, settings) -> np.ndarray:
    first = data[block_names[0]].subject_ids
    for b in block_names[1:]:
        if data[b].subject_ids != first:
            raise ValueError(f"a supplied schedule orders one subject list, but blocks {block_names[0]!r} and {b!r} "
                             f"retain different subjects or a different order ({len(first)} vs "
                             f"{len(data[b].subject_ids)})")
    schedule = check_schedule(schedule, len(first))
    if schedule.shape[0] != settings.n_permutations:
        raise ValueError(f"the supplied schedule has {schedule.shape[0]} permutations, settings.n_permutations is "
                         f"{settings.n_permutations} — make them agree (the manifest echoes both)")
    return schedule


# --- the analysed dataset ------------------------------------------------------------------

def regression_dataset(
    bundle: RoiSetBundle,
    block: str,
    *,
    settings: RegressionSettings,
    label: str = "cohort",
    subject_table,
    covariates_table=None,
) -> RegressionData:
    """The block exactly as :func:`run_regression` analyses it — public so a caller can
    cross-check against another statistic on the identical rows (e.g. behavioural PLSC
    saliences)."""
    ds, report = assemble_one_group(bundle, block, label=label)
    deduped = block in DEDUPE_BLOCKS
    if deduped:
        ds = dedupe_symmetric(ds, bundle.meta["roi_names"], what=block)
    return _analysed(ds, block, settings=settings, label=label, subject_table=subject_table,
                     covariates_table=covariates_table, report=asdict(report), fc_deduplicated=deduped)


def _analysed(ds: AnalysisDataset, block: str, *, settings: RegressionSettings, label: str, subject_table,
              covariates_table, report: dict, fc_deduplicated: bool) -> RegressionData:
    """The subject-table join and the Option B listwise drop on a block's rows (both in-sample runners;
    the cross-validated runner has its own twin, ``cvregress_run.cv_dataset``)."""
    meta = ds.sample_meta
    y, y_in = align_table(subject_table, meta, (settings.outcome,),
                          folder_labels=folder_labels(subject_table, label), role="outcome")
    C = c_in = None
    if settings.covariates:
        C, c_in = align_table(covariates_table, meta, settings.covariates,
                              folder_labels=folder_labels(covariates_table, label), role="covariate")
    ids = meta["subject_id"].astype(str).tolist()
    keep, dropped = listwise(ids, y[:, 0], y_in, settings.covariates, C, c_in)
    if not keep.any():
        raise ValueError(f"block {block!r}: no subject is left after the listwise drop on "
                         f"{settings.outcome!r} + covariates {list(settings.covariates)} ({dropped})")
    idx = np.flatnonzero(keep)
    ds = subset_dataset(ds, idx)
    x = y[idx, 0]
    Z = None if C is None else C[idx]
    ds = replace(ds, confounds=Z)
    stats = outcome_stats(x, settings.outcome, block)
    return RegressionData(block=block, dataset=ds, x=x, Z=Z, reliability=reliability(ds),
                          report=report, dropped=dropped, fc_deduplicated=fc_deduplicated,
                          outcome_stats=stats)


def excluded_subjects(manifest: Mapping, block: str) -> set[str]:
    """The subjects of the run's bundle that a ③ regression run did NOT analyse in ``block``.

    The block's QC-unusable subjects (``exclusion_report.<block>.unusable_0``, or
    ``unusable_low`` in a manifest written before 0.1.0: not
    ``include_group``, so they never entered) and every ``per_block.<block>.dropped``
    reason (``not_in_table``, ``missing_outcome``, ``missing_covariate``; the first two
    sets are disjoint from the third by construction, a subject missing several
    covariates is listed under each). The bundle ids themselves are not in the
    manifest — :func:`retained_subjects` takes them. A derived-features run
    (:func:`run_regression_features`) has no QC exclusions to report: only the drops.
    """
    try:
        d = manifest["per_block"][block]["dropped"]
        unusable = set(_unusable(manifest, block))
    except KeyError as err:
        raise ValueError(f"manifest has no per_block / exclusion_report entry for block {block!r}") from err
    return unusable | set(d["not_in_table"]) | set(d["missing_outcome"]) | {
        s for ids in d["missing_covariate"].values() for s in ids}


def retained_subjects(manifest: Mapping, block: str, bundle_ids=None) -> list[str]:
    """The subjects a ③ regression run analysed in ``block``, in bundle order.

    A current run records them (``per_block.<block>.retained``); that list is
    returned once it is consistent with the manifest: no repeats, none of
    :func:`excluded_subjects`, and ``n_retained`` = ``n_subjects`` entries. With
    ``bundle_ids`` it must also equal the rebuild below, list for list. Without
    ``bundle_ids`` the record is required (a :class:`ValueError` names the missing key).

    An older run records only who was left out, so the list is rebuilt from
    ``bundle_ids``: ``bundle_ids`` minus :func:`excluded_subjects`, in ``bundle_ids``
    order. ``bundle_ids`` must be the bundle the run read: every recorded id must be
    in it, and the counts must match the manifest's — ``n_retained + n_dropped``
    entered the listwise drop (the bundle minus the QC-unusable), ``n_retained`` =
    ``n_subjects`` stayed; anything else is a :class:`ValueError`.
    """
    excluded = excluded_subjects(manifest, block)
    pb = manifest["per_block"][block]
    recorded = pb.get("retained")
    if recorded is not None:
        _check_recorded(recorded, excluded, pb, block)
    elif bundle_ids is None:
        raise ValueError(f"block {block!r}: the manifest has no per_block.{block}.retained (an artifact written "
                         "before the retained-id record); pass the bundle's ids to rebuild the list")
    if bundle_ids is None:
        return [str(s) for s in recorded]
    out = _rebuild_retained(excluded, pb, _unusable(manifest, block), block, bundle_ids)
    if recorded is not None and [str(s) for s in recorded] != out:
        raise ValueError(f"block {block!r}: per_block.{block}.retained ({len(recorded)}) is not the list "
                         f"rebuilt from bundle_ids ({len(out)}, in bundle order) — not the bundle this run read")
    return out


def _unusable(manifest: Mapping, block: str) -> list:
    """The block's QC-unusable ids; none for a derived-features run (no exclusion report: the
    caller chose the rows, :func:`run_regression_features`)."""
    if manifest.get("derived_features") and manifest.get("exclusion_report") is None:
        return []
    return exclusion_field(manifest["exclusion_report"][block], "unusable", 0)


def _check_recorded(recorded, excluded: set[str], pb: Mapping, block: str) -> None:
    d = pb["dropped"]
    ids = [str(s) for s in recorded]
    if len(set(ids)) != len(ids):
        raise ValueError(f"block {block!r}: per_block.{block}.retained repeats {len(ids) - len(set(ids))} id(s)")
    if excluded & set(ids):
        raise ValueError(f"block {block!r}: {len(excluded & set(ids))} id(s) in per_block.{block}.retained are "
                         "also recorded as dropped or unusable")
    if len(ids) != d["n_retained"] or len(ids) != pb["n_subjects"]:
        raise ValueError(f"block {block!r}: per_block.{block}.retained holds {len(ids)} ids, the manifest says "
                         f"{d['n_retained']} retained / n_subjects {pb['n_subjects']}")


def _rebuild_retained(excluded: set[str], pb: Mapping, unusable, block: str, bundle_ids) -> list[str]:
    d = pb["dropped"]
    n_unusable = len(unusable)
    ids = list(bundle_ids)
    if len(set(ids)) != len(ids):
        raise ValueError(f"bundle_ids repeat {len(ids) - len(set(ids))} id(s)")
    absent = excluded - set(ids)
    if absent:
        raise ValueError(f"block {block!r}: {len(absent)} subject(s) the manifest records as dropped or unusable "
                         "are not in bundle_ids — not the bundle this run read")
    if len(excluded) != n_unusable + d["n_dropped"] or len(ids) - n_unusable != d["n_retained"] + d["n_dropped"]:
        raise ValueError(f"block {block!r}: {len(ids)} bundle ids, {n_unusable} unusable and {len(excluded) - n_unusable} "
                         f"dropped do not match the manifest ({d['n_retained']} retained + {d['n_dropped']} dropped)")
    out = [s for s in ids if s not in excluded]
    if len(out) != d["n_retained"] or len(out) != pb["n_subjects"]:
        raise ValueError(f"block {block!r}: {len(out)} rebuilt, the manifest says {d['n_retained']} retained / "
                         f"n_subjects {pb['n_subjects']}")
    return out


# --- families -------------------------------------------------------------------------------------

def _family_blocks(families, block_names) -> dict[str, dict[str, tuple | None]]:
    """Normalise + validate ``settings.families`` against the resolved blocks (ids checked later)."""
    if families is None:
        return {}
    if not isinstance(families, Mapping):
        raise ValueError(f"settings.families must be a mapping {{name: {{block: ids | None}}}}, "
                         f"got {type(families).__name__}")
    out: dict[str, dict[str, tuple | None]] = {}
    for name, by_block in families.items():
        if not isinstance(name, str) or not name or any(c in name for c in "/\\ "):
            raise ValueError(f"family name {name!r} must be a non-empty string without '/', '\\' or spaces "
                             "(it names a file)")
        if not isinstance(by_block, Mapping) or not by_block:
            raise ValueError(f"family {name!r} must map at least one block to feature ids (or None)")
        spec: dict[str, tuple | None] = {}
        for block, ids in by_block.items():
            if block not in block_names:
                raise ValueError(f"family {name!r} names block {block!r}, which is not analysed in this run "
                                 f"(blocks: {list(block_names)})")
            if ids is not None:
                if isinstance(ids, str):
                    raise ValueError(f"family {name!r} block {block!r}: give a tuple of feature ids, not "
                                     f"the string {ids!r}")
                ids = tuple(str(i) for i in ids)
                if not ids:
                    raise ValueError(f"family {name!r} block {block!r}: empty feature list (use None for "
                                     "every feature of the block)")
                if len(set(ids)) != len(ids):
                    raise ValueError(f"family {name!r} block {block!r}: feature ids repeat: {list(ids)}")
            spec[block] = ids
        out[name] = spec
    return out


def _family_feature_ids(families, data: dict[str, RegressionData]) -> dict[str, dict[str, tuple]]:
    """Resolve None → every feature, check ids exist, and check the subject lists agree."""
    out: dict[str, dict[str, tuple]] = {}
    for name, by_block in families.items():
        resolved: dict[str, tuple] = {}
        subjects = None
        for block, ids in by_block.items():
            d = data[block]
            have = list(map(str, d.dataset.feature_ids))
            if ids is None:
                ids = tuple(have)
            missing = [i for i in ids if i not in set(have)]
            if missing:
                raise ValueError(f"family {name!r}: feature id(s) {missing} are not in block {block!r} "
                                 f"(e.g. {have[:5]}{'; fc is folded to a<>b pairs' if d.fc_deduplicated else ''})")
            resolved[block] = tuple(ids)
            if subjects is None:
                subjects, first = d.subject_ids, block
            elif d.subject_ids != subjects:
                only_a = sorted(set(subjects) - set(d.subject_ids))
                only_b = sorted(set(d.subject_ids) - set(subjects))
                raise ValueError(
                    f"family {name!r}: blocks {first!r} and {block!r} retain different subjects or a different "
                    f"order ({len(subjects)} vs {len(d.subject_ids)}; only in {first!r}: {only_a[:5]}, only in "
                    f"{block!r}: {only_b[:5]}); a family null needs one shared row order — check the blocks' "
                    "inclusion columns and the listwise drop")
        out[name] = resolved
    return out


def _positions(d: RegressionData, ids) -> np.ndarray:
    pos = {str(f): k for k, f in enumerate(d.dataset.feature_ids)}
    return np.array([pos[i] for i in ids], dtype=np.intp)


def _families(fam_ids, data, results) -> RegressionFamilies:
    rows, nulls = [], {}
    for name, by_block in fam_ids.items():
        members, picks = [], []
        for block, ids in by_block.items():
            res, idx = results[block], _positions(data[block], ids)
            members.append(FamilyMember(name=block, t=res.t[idx], p_perm=res.p_perm[idx],
                                        max_abs_t_null=res.subset_max_null[name],
                                        schedule_hash=res.schedule_hash))
            picks.append((block, ids, idx))
        fc = family_correction(members)
        for (block, ids, idx), fdr, fwer in zip(picks, fc.p_perm_fdr, fc.p_perm_fwer):
            res, d = results[block], data[block]
            fm = d.dataset.feature_meta.iloc[idx]
            rel = d.reliability.reindex(list(ids)).to_numpy(dtype=float)
            rows.append(pd.DataFrame({
                "family": name, "block": block, "feature_id": list(ids),
                "roi_source": fm["roi_source"].to_numpy(), "roi_target": fm["roi_target"].to_numpy(),
                "n_used": res.n, "b": res.b[idx], "t": res.t[idx], "df": float(res.df),
                "partial_r": res.partial_r[idx], "p_unc": res.p_unc[idx], "p_perm": res.p_perm[idx],
                "p_perm_fdr_family": fdr, "p_perm_fwer_family": fwer,
                "reliability_icc_c": rel, "disattenuation_ceiling": disattenuation_ceiling(rel),
            }))
        nulls[name] = pd.DataFrame({"perm": np.arange(fc.max_abs_t_null.size),
                                    "max_abs_t": fc.max_abs_t_null})[list(PERMNULL_COLUMNS)]
    return RegressionFamilies(table=pd.concat(rows, ignore_index=True), nulls=nulls)


# --- tables + manifest --------------------------------------------------------------------------------

def _tables(d: RegressionData, res: RegressionResult) -> RegressionBlockResults:
    fm = d.dataset.feature_meta
    rel = d.reliability.reindex(fm.index).to_numpy(dtype=float)
    features = pd.DataFrame({
        "roi_source": fm["roi_source"].to_numpy(),
        "roi_target": fm["roi_target"].to_numpy(),
        "is_diagonal": fm["is_diagonal"].to_numpy(dtype=bool),
        "n_used": np.full(len(fm), res.n, dtype=int),
        "b": res.b, "se": res.se, "t": res.t, "df": np.full(len(fm), float(res.df)),
        "partial_r": res.partial_r,
        "p_unc": res.p_unc, "p_fdr": res.p_fdr,
        "p_perm": res.p_perm, "p_perm_fdr": res.p_perm_fdr, "p_perm_fwer": res.p_perm_fwer,
        "reliability_icc_c": rel, "disattenuation_ceiling": disattenuation_ceiling(rel),
    }, index=pd.Index(fm.index, name="feature_id"))
    permnull = pd.DataFrame({"perm": np.arange(res.max_abs_t_null.size), "max_abs_t": res.max_abs_t_null})
    return RegressionBlockResults(features=features, permnull=permnull[list(PERMNULL_COLUMNS)])


def _manifest(*, run_id, roi_set_label, label, settings, block_names, motion, per_block, data, fam_ids,
              fam_out, n_schedules, bundle, subject_table, covariates_table) -> dict:
    stats = [per_block[b]["outcome"] for b in block_names]
    shared = stats[0] if all(s == stats[0] for s in stats) else None
    family_summary = None
    if fam_out is not None:
        t = fam_out.table
        family_summary = {
            name: {"n_tests": int(((t["family"] == name) & np.isfinite(t["p_perm"].to_numpy(dtype=float))).sum()),
                   "blocks": list(fam_ids[name]),
                   "n_subjects": int(per_block[next(iter(fam_ids[name]))]["n_subjects"]),
                   "n_perm_fdr_below_alpha": int(((t["family"] == name)
                                                  & (t["p_perm_fdr_family"] < settings.fdr_alpha)).sum())}
            for name in fam_ids
        }
    return jsonable({
        "analysis": ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "roi_set_label": roi_set_label,
        "design": "single",
        "label": label,
        "folder_labels": [label],
        "blocks": list(block_names),
        **run_echo(settings.components, motion),
        "outcome": {"column": settings.outcome, "subject_table": table_name(subject_table),
                    "stats": shared,
                    "stats_note": None if shared is not None
                    else "the analysed rows differ by block — see per_block.<block>.outcome"},
        "outcome_reliability": OUTCOME_RELIABILITY,
        "outcome_reliability_note": OUTCOME_RELIABILITY_NOTE,
        "model": MODEL,
        "method": METHOD,
        "permutation": PERMUTATION,
        "n_permutations": settings.n_permutations,
        "seed": settings.seed,
        "schedule": {"seed": settings.seed, "n_permutations": settings.n_permutations,
                     "n_distinct_subject_lists": n_schedules},
        "mcc": {"primary": "BH-FDR on p_perm within the family (p_perm_fdr per block; "
                           "p_perm_fdr_family in families.parquet)",
                "fdr": "benjamini_hochberg", "fwer": "permutation_max_t"},
        "fdr_alpha": settings.fdr_alpha,
        "families": {name: {b: list(ids) for b, ids in by_block.items()} for name, by_block in fam_ids.items()},
        "family_summary": family_summary,
        "covariates": list(settings.covariates),
        "confound_adjustment": CONFOUND_ADJUSTMENT if settings.covariates else None,
        "reliability_criterion": "icc_c",
        "fc_ec_comparison": settings.fc_ec_comparison,
        "subject_table": table_name(subject_table),
        "covariates_table": table_name(covariates_table),
        "per_block": per_block,
        # null without a bundle (run_regression_features: derived features, DERIVED_NULL_KEYS)
        "exclusion_report": None if bundle is None else {b: data[b].report for b in block_names},
        "ec_symmetry": None if bundle is None else {label: symmetry_stats(bundle)},
        "source_bundles": None if bundle is None else {label: dict(bundle.meta)},
        "settings_echo": {**asdict(settings), "blocks": list(block_names),
                          "families": {k: {b: (None if v is None else list(v)) for b, v in m.items()}
                                       for k, m in (settings.families or {}).items()} or None},
    })


def _check_blocks(blocks) -> None:
    if not blocks:
        raise ValueError("settings.blocks is empty")
    check_block_names(blocks)
    if len(set(blocks)) != len(blocks):
        raise ValueError(f"settings.blocks has duplicates: {blocks}")


def _check_settings(settings, label, subject_table, covariates_table) -> None:
    if not isinstance(settings.outcome, str) or not settings.outcome:
        raise ValueError("settings.outcome must name the outcome column of subject_table")
    if settings.outcome in settings.covariates:
        raise ValueError(f"the outcome {settings.outcome!r} is also a covariate")
    if len(set(settings.covariates)) != len(settings.covariates):
        raise ValueError(f"settings.covariates has duplicates: {settings.covariates}")
    if int(settings.n_permutations) < 1:
        raise ValueError("n_permutations must be >= 1 (the runner always reports permutation p values)")
    if not 0 < settings.fdr_alpha < 1:
        raise ValueError(f"fdr_alpha must lie in (0, 1), got {settings.fdr_alpha}")
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string (the bundle's folder label)")
    if subject_table is None:
        raise ValueError("run_regression / run_regression_features need a subject_table holding the outcome column")
    check_covariate_args(settings.covariates, covariates_table)
