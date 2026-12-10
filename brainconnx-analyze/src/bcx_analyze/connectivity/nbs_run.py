"""NBS vertical slice — the connectivity runner (results format §3.6, D17).

Mirrors :mod:`bcx_analyze.connectivity.massuniv_run`. Given two loaded bundles +
a ROI-set label + settings, per feature block it: assembles a two-group
:class:`~bcx_analyze.core.dataset.AnalysisDataset`
(:func:`~bcx_analyze.connectivity.features.assemble_two_group`); optionally
residualises ``X`` on covariates once, pre-test (D6, exactly as the
mass-univariate runner); runs the NBS engine
(:func:`~bcx_analyze.connectivity.nbs.nbs_test`) with the block's node order
taken from ``meta.roi_names``; echoes ``feature_meta`` into the per-edge table
(D23 back-projection); and writes interface ③ (§3.6).

``ec_offdiag`` is the primary block, ``fc`` the comparison track (D12) — never
pooled (D14). Only between-ROI blocks are admissible (NBS is a graph statistic
over between-ROI edges); ``ec_self`` raises. For the symmetric FC block the
three component rules coincide.

**Pair blocks (D15).** ``ec_asym`` / ``ec_sym`` are admitted: each feature is one
unordered ROI pair, so the graph has exactly one edge per pair and ``extent``
under ``rule="symmetrise"`` is the number of pairs (equal to ``n_edges``; no
halving, unlike FC). Edge orientation in a pair block is just ``roi_names``
order, so ``rule="weak"`` / ``"strong"`` have no meaning there and the runner
refuses them with :class:`NbsError`. For ``ec_asym`` the *sign* of an edge's t
also follows that orientation (positive ⇒ the earlier-ROI→later-ROI direction
grew), so ``tail="pos"`` / ``"neg"`` are allowed but arbitrary; ``tail="both"``
(the default) is the meaningful choice. Every manifest echoes the per-folder EC
symmetry summary as ``"ec_symmetry"``.

**Components and motion (D32).** ``settings.components`` (check-boxes
``ec_offdiag`` / ``ec_self`` / ``fc``) picks the blocks via
:func:`~bcx_analyze.connectivity.components.resolve_blocks` with the
``ec_within`` / ``fc_within`` blocks dropped (self-loops are not edges);
ticking ``ec_self`` is refused — NBS is between-ROI edges only.
``settings.motion_covariate`` as in every runner: unset → one
:class:`~bcx_analyze.connectivity.covariates.MotionWarning` per run and
``motion_adjusted: false``.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity._common import default_run_id, single_design
from bcx_analyze.connectivity.bundle import RoiSetBundle
from bcx_analyze.connectivity.components import (
    COMPONENTS,
    check_components,
    component_of,
    is_grouped_bundle,
    resolve_blocks,
    run_echo,
)
from bcx_analyze.connectivity.covariates import (
    adjust_for_covariates,
    check_covariate_args,
    check_motion,
)
from bcx_analyze.connectivity.features import (
    DEFAULT_FOLDER_LABELS,
    BLOCKS,
    WITHIN_BLOCKS,
    ExclusionReport,
    assemble_two_group,
    symmetry_summary,
)
from bcx_analyze.connectivity.nbs import NbsError, NbsResult, NbsWarning, effective_thresholds, nbs_test
from bcx_analyze.core.massuniv import TEST_BY_DESIGN, detect_design
from bcx_analyze.core.results import (
    NBS_ANALYSIS,
    NBS_COMPONENT_COLUMNS,
    NBS_EDGE_COLUMNS,
    NBS_PERMNULL_COLUMNS,
    NbsBlockResults,
    Results,
    read_results,
    write_results,
)

PRIMARY_BLOCK = "ec_offdiag"
COMPARISON_BLOCK = "fc"
DEFAULT_BLOCKS = (PRIMARY_BLOCK, COMPARISON_BLOCK)
CONFOUND_ADJUSTMENT = "ols_residualization_pre_test"
SIGNIFICANCE_ALPHA = 0.05          # for the manifest's n_significant_components count
_META_COLS = ("roi_source", "roi_target")


@dataclass(frozen=True)
class NbsSettings:
    """The frozen knobs for an NBS run (echoed to the manifest).

    At most one of ``threshold_t`` / ``threshold_p`` may be set: an explicit
    ``threshold_t`` is used as it is; with neither, ``threshold_p = 0.001``
    (two-sided uncorrected per-edge p) applies, resolved to a t threshold from the
    observed df. The manifest records the pair the run used. ``tail`` ∈ {both, pos, neg}; ``rule`` ∈
    {symmetrise, weak, strong} (D17's directed-graph handling); ``statistic`` ∈
    {extent, intensity}.

    ``blocks`` may name the D15 pair blocks ``ec_asym`` / ``ec_sym``. They require
    ``rule="symmetrise"`` (one undirected edge per ROI pair; the directed rules
    raise). For ``ec_asym``, ``tail="pos"`` / ``"neg"`` test a direction defined
    only by ``roi_names`` order (positive t ⇒ the earlier→later direction grew),
    so prefer the default ``tail="both"``.
    """

    threshold_t: float | None = None
    threshold_p: float | None = None               # None and no threshold_t → 0.001 (R117)
    tail: str = "both"
    rule: str = "symmetrise"
    statistic: str = "extent"
    n_permutations: int = 5000
    seed: int = 0
    covariates: tuple[str, ...] = ()     # D6: columns of covariates_table to residualise on
    blocks: tuple[str, ...] | None = None          # None → DEFAULT_BLOCKS, or from components (D32)
    components: tuple[str, ...] | None = None      # D32 check-boxes: ec_offdiag / fc (ec_self refused)
    motion_covariate: str | None = None            # D32: must also be in covariates; unset → MotionWarning


def run_nbs(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle,
    roi_set_label: str,
    *,
    settings: NbsSettings | None = None,
    covariates_table=None,
    results_root: str | Path,
    run_id: str | None = None,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
) -> Results:
    """Run the NBS slice over ``settings.blocks`` and write interface ③ (§3.6).

    ``covariates_table`` (DataFrame or CSV path, §1.8) must be given iff
    ``settings.covariates`` is non-empty. Pair blocks (``ec_asym`` / ``ec_sym``)
    need ``settings.rule == "symmetrise"``; for ``ec_asym`` a one-sided ``tail``
    is orientation-dependent (see :class:`NbsSettings`). Returns the artifact
    read back from disk (so the returned object is exactly what was persisted).
    """
    settings = settings or NbsSettings()
    threshold_t, threshold_p = effective_thresholds(settings.threshold_t, settings.threshold_p)
    settings = replace(settings, threshold_t=threshold_t, threshold_p=threshold_p)   # the pair the run uses
    check_covariate_args(settings.covariates, covariates_table)
    _check_components(settings.components)
    block_names = resolve_blocks(settings.blocks, settings.components,
                                 grouped=is_grouped_bundle(bundle_0), default=DEFAULT_BLOCKS,
                                 within=False)
    _check_blocks(block_names, settings.rule)
    if "ec_asym" in block_names and settings.tail in ("pos", "neg"):
        warnings.warn(
            f"NBS on 'ec_asym' with tail={settings.tail!r}: the sign of an ec_asym edge's t follows "
            "only the roi_names order (positive = the earlier ROI -> later ROI direction grew in the "
            "second folder), so a one-sided test picks a direction by ROI order; tail='both' is the "
            "meaningful choice",
            NbsWarning, stacklevel=2,
        )
    roi_names = _roi_names(bundle_0, bundle_1)
    run_id = run_id or default_run_id("nbs")
    motion = check_motion(settings.motion_covariate, settings.covariates,
                          analysis=NBS_ANALYSIS, run_id=run_id)

    blocks: dict[str, NbsBlockResults] = {}
    per_block_meta: dict[str, dict] = {}
    exclusion_echo: dict[str, dict] = {}
    designs: set[str] = set()
    resolved: dict[str, dict] = {}

    for block in block_names:
        dataset, report = assemble_two_group(
            bundle_0, bundle_1, block, folder_labels=folder_labels
        )
        designs.add(detect_design(dataset.groups, dataset.y))
        dataset = adjust_for_covariates(
            dataset, settings.covariates, covariates_table, folder_labels=folder_labels
        )
        try:
            res = nbs_test(
                dataset, roi_names,
                threshold_t=settings.threshold_t,
                threshold_p=settings.threshold_p,
                tail=settings.tail,
                rule=settings.rule,
                statistic=settings.statistic,
                n_permutations=settings.n_permutations,
                seed=settings.seed,
            )
        except NbsError as err:
            raise NbsError(f"block {block!r}: {err}") from err

        blocks[block] = NbsBlockResults(
            components=_components_table(res),
            permnull=_permnull_table(res),
            edges=_edges_table(dataset, res),
        )
        resolved[block] = {"threshold_t": res.threshold_t, "df": res.df}
        per_block_meta[block] = {
            "n_subjects": int(np.unique(dataset.groups).size),
            "n_samples": int(dataset.n_samples),
            "n_features": int(dataset.n_features),
            "n_nodes": int(len(roi_names)),
            "n_suprathreshold": int(res.suprathreshold.sum()),
            "n_components": int(res.n_components),
            "n_significant_components": int(
                (res.components["p_fwer"] < SIGNIFICANCE_ALPHA).sum()
            ),
            "component": component_of(block),
        }
        exclusion_echo[block] = (
            asdict(report) if isinstance(report, ExclusionReport) else dict(report)
        )

    design = single_design(designs)
    manifest = _manifest(
        run_id=run_id,
        roi_set_label=roi_set_label,
        design=design,
        settings=settings,
        block_names=block_names,
        motion=motion,
        resolved=resolved,
        per_block_meta=per_block_meta,
        exclusion_echo=exclusion_echo,
        bundle_0=bundle_0,
        bundle_1=bundle_1,
        folder_labels=folder_labels,
    )

    write_results(results_root, run_id, manifest, blocks)
    return read_results(Path(results_root) / run_id)


# --- per-block assembly ------------------------------------------------------

def _components_table(res: NbsResult) -> pd.DataFrame:
    return res.components[list(NBS_COMPONENT_COLUMNS)].reset_index(drop=True)


def _permnull_table(res: NbsResult) -> pd.DataFrame:
    return pd.DataFrame(
        {"perm": np.arange(res.n_permutations), "max_stat": res.null_max_stat},
        columns=list(NBS_PERMNULL_COLUMNS),
    )


def _edges_table(dataset, res: NbsResult) -> pd.DataFrame:
    """One block's per-edge interface-③ table: meta echo (D23) + t + membership."""
    fm = dataset.feature_meta
    out = pd.DataFrame(index=fm.index)
    for c in _META_COLS:
        out[c] = fm[c]
    out["t"] = res.t
    out["suprathreshold"] = res.suprathreshold.astype(bool)
    out["component_id"] = res.component_id.astype(np.int64)
    return out[list(NBS_EDGE_COLUMNS)]


# --- manifest ----------------------------------------------------------------

def _manifest(
    *, run_id, roi_set_label, design, settings, block_names, motion, resolved, per_block_meta,
    exclusion_echo, bundle_0, bundle_1, folder_labels,
) -> dict:
    # The threshold is resolved from the observed df, which is shared by every
    # block of one paired run (n_subj − 1). Blocks can differ in N (D14), so the
    # per-block resolution is echoed too; the top-level value is the primary
    # block's (or the first block's when the primary was not run).
    lead = PRIMARY_BLOCK if PRIMARY_BLOCK in resolved else block_names[0]
    return {
        "analysis": NBS_ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "roi_set_label": roi_set_label,
        "design": design,
        "test": TEST_BY_DESIGN[design],
        "blocks": list(block_names),
        **run_echo(settings.components, motion),
        "primary_block": PRIMARY_BLOCK,
        "comparison_block": COMPARISON_BLOCK,
        "threshold_t": resolved[lead]["threshold_t"],
        "threshold_p": settings.threshold_p,
        "df": resolved[lead]["df"],
        "threshold_by_block": resolved,
        "tail": settings.tail,
        "rule": settings.rule,
        "statistic": settings.statistic,
        "n_permutations": settings.n_permutations,
        "mcc": {"fwer": "nbs_max_component"},
        "significance_alpha": SIGNIFICANCE_ALPHA,
        "covariates": list(settings.covariates),
        "confound_adjustment": CONFOUND_ADJUSTMENT if settings.covariates else None,
        "per_block": per_block_meta,
        "exclusion_report": exclusion_echo,
        "ec_symmetry": symmetry_summary(bundle_0, bundle_1, folder_labels),
        "source_bundles": {
            folder_labels[0]: dict(bundle_0.meta),
            folder_labels[1]: dict(bundle_1.meta),
        },
        "settings_echo": {
            "threshold_t": settings.threshold_t,
            "threshold_p": settings.threshold_p,
            "tail": settings.tail,
            "rule": settings.rule,
            "statistic": settings.statistic,
            "n_permutations": settings.n_permutations,
            "seed": settings.seed,
            "covariates": list(settings.covariates),
            "blocks": list(block_names),
            "components": None if settings.components is None else list(settings.components),
            "motion_covariate": settings.motion_covariate,
        },
    }


# --- helpers -----------------------------------------------------------------

def _check_components(components) -> None:
    if components is None:
        return
    if "ec_self" in check_components(components):
        raise NbsError(
            f"component 'ec_self' ({COMPONENTS['ec_self']}) cannot run under NBS: NBS is a graph "
            f"statistic over between-ROI edges and a self-connection is not an edge (D32) — "
            f"analyse self-connections with mass-univariate, classification, tuning or PLSC, "
            f"and tick only 'ec_offdiag' / 'fc' here"
        )


def _check_blocks(blocks: tuple[str, ...], rule: str) -> None:
    if not blocks:
        raise NbsError("settings.blocks is empty")
    for b in blocks:
        if b not in BLOCKS:
            raise NbsError(f"unknown block {b!r}; known: {sorted(BLOCKS)}")
        spec = BLOCKS[b]
        if b in WITHIN_BLOCKS:
            raise NbsError(
                f"block {b!r} is a within-group block (D13): its features are group "
                f"self-loops (each group's mean within-group edge), not edges between "
                f"nodes, so no graph can be built — NBS runs on the between-group "
                f"blocks (ec_offdiag / fc / ec_asym / ec_sym) of a grouped bundle"
            )
        if spec.partition != "offdiag":
            raise NbsError(
                f"block {b!r} is not an off-diagonal block; NBS runs on between-ROI edges only"
            )
        if spec.combine is not None and rule != "symmetrise":
            raise NbsError(
                f"block {b!r} is a pair block (one undirected edge per ROI pair, D15); "
                f"rule={rule!r} needs directed edges and is meaningless here — "
                f"use rule='symmetrise'"
            )


def _roi_names(bundle_0: RoiSetBundle, bundle_1: RoiSetBundle) -> list[str]:
    lo = list(bundle_0.meta.get("roi_names") or [])
    hi = list(bundle_1.meta.get("roi_names") or [])
    if not lo:
        raise NbsError(f"bundle {bundle_0.label!r} has no meta.roi_names")
    if lo != hi:
        raise NbsError("meta.roi_names differ across folders; ROI sets are not comparable")
    return lo
