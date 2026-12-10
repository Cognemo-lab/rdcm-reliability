"""Classification vertical slice — the connectivity runner (results format §3.5).

Mirrors :mod:`bcx_analyze.connectivity.massuniv_run`, one layer over the generic
ML core. Given two loaded bundles + a ROI-set label + settings, per feature block
it: assembles a two-group :class:`~bcx_analyze.core.dataset.AnalysisDataset`
(:func:`~bcx_analyze.connectivity.features.assemble_two_group`); builds the in-fold
pipeline — an in-fold :class:`~bcx_analyze.core.infold.ReliabilityFilter` (split-half
SEM, ``top_k`` clipped to the block's P), an optional ``StandardScaler``, and the
chosen estimator; runs the CV-level permutation test
(:func:`~bcx_analyze.core.cvperm.cv_permutation_test`); echoes ``feature_meta``
into the per-feature table (D23 back-projection); and writes interface ③.

``ec_offdiag`` is the primary block, ``fc`` the comparison track (D12) — never
pooled (D14). The D15 pair blocks ``ec_asym`` / ``ec_sym`` run through the same
path by name; the manifest echoes the per-folder EC symmetry summary as
``"ec_symmetry"``. Every model and metric is computed in the generic core; this
module only wires blocks to it and records provenance.

**Covariates (D6).** When ``settings.covariates`` names columns of a
``covariates_table`` (interface ① §1.8), the table is attached as
``dataset.confounds`` and a :class:`~bcx_analyze.core.confounds.ConfoundResidualizer`
is prepended as the **first** in-fold step, so the betas are fitted on each
fold's train rows and applied to its test rows (never on labels). Because it is a
pipeline step, the D11 whole-pipeline permutation re-runs it under the null with
no further wiring. There is no automatic adjusted-vs-unadjusted double run: run
twice and let the manifest's ``"covariates"`` list tell the artifacts apart.

**Components and motion (D32).** ``settings.components`` (check-boxes
``ec_offdiag`` / ``ec_self`` / ``fc``) picks the blocks via
:func:`~bcx_analyze.connectivity.components.resolve_blocks`; ``None`` keeps the
``blocks`` behaviour. ``settings.motion_covariate`` names the motion column
(also in ``covariates``); unset → one :class:`~bcx_analyze.connectivity.covariates.MotionWarning`
per run and ``motion_adjusted: false`` in the manifest. Never a gate.
``settings.fc_ec_comparison`` (the fourth check-box) replays the written artifact
through :func:`~bcx_analyze.connectivity.compare_run.compare_fc_ec` into
``<run>/fc_ec_comparison/``; it needs the ``ec_offdiag`` and ``fc`` blocks (③ §3.11).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from bcx_analyze.connectivity._common import default_run_id, single_design
from bcx_analyze.connectivity.bundle import RoiSetBundle
from bcx_analyze.connectivity.compare_run import compare_fc_ec, require_fc_ec_blocks
from bcx_analyze.connectivity.components import (
    component_of,
    is_grouped_bundle,
    resolve_blocks,
    run_echo,
)
from bcx_analyze.connectivity.covariates import attach_covariates, check_covariate_args, check_motion
from bcx_analyze.connectivity.features import (
    DEFAULT_FOLDER_LABELS,
    ExclusionReport,
    assemble_two_group,
    symmetry_summary,
)
from bcx_analyze.core.confounds import ConfoundResidualizer
from bcx_analyze.core.cv import check_class_subjects
from bcx_analyze.core.cvperm import cv_permutation_test, empirical_p
from bcx_analyze.core.infold import InFoldPipeline, ReliabilityFilter, SklearnStep
from bcx_analyze.core.massuniv import detect_design
from bcx_analyze.core.models import make_model
from bcx_analyze.core.reliability import check_ml_criterion
from bcx_analyze.core.results import (
    CLASSIFICATION_ANALYSIS,
    CLASSIFICATION_PERMNULL_COLUMNS,
    ClassificationBlockResults,
    Results,
    read_results,
    write_results,
)

PRIMARY_BLOCK = "ec_offdiag"
COMPARISON_BLOCK = "fc"
DEFAULT_BLOCKS = (PRIMARY_BLOCK, COMPARISON_BLOCK)
_META_COLS = ("roi_source", "roi_target", "is_diagonal")
_POOLED_METRICS = ("acc", "sensitivity", "specificity", "bac", "auc")


@dataclass(frozen=True)
class ClassificationSettings:
    """The frozen knobs for a classification run (echoed to the manifest)."""

    model: str = "logreg"
    n_splits: int = 5
    reliability_criterion: str = "sem_rel"          # "sem_rel" (default) | "sem" (lower = kept; D8)
    # D27 defaults, from a whole-brain sweep + nested CV on a diffuse two-condition
    # effect: a large reliability budget under heavy L2 shrinkage won (top_k
    # plateaued by 5000; C=0.001 was the modal choice). The original placeholder
    # was top_k=500, C=1.0. Re-tune per dataset with run_classification_tuning.
    top_k: int = 5000
    C: float = 0.001
    standardize: bool = True
    n_permutations: int = 1000
    seed: int = 0
    covariates: tuple[str, ...] = ()     # D6: columns of covariates_table to residualise on
    blocks: tuple[str, ...] | None = None          # None → DEFAULT_BLOCKS, or from components (D32)
    components: tuple[str, ...] | None = None      # D32 check-boxes: ec_offdiag / ec_self / fc
    motion_covariate: str | None = None            # D32: must also be in covariates; unset → MotionWarning
    fc_ec_comparison: bool = False                 # D32 fourth check-box: replay EC vs FC after the run

    def __post_init__(self):
        check_ml_criterion(self.reliability_criterion)   # "sem_rel" | "sem" (R120)


CONFOUND_ADJUSTMENT = "ols_residualization_in_fold"


def run_classification(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle,
    roi_set_label: str,
    *,
    settings: ClassificationSettings | None = None,
    results_root: str | Path,
    run_id: str | None = None,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
    covariates_table=None,
) -> Results:
    """Run the classification slice over ``blocks`` and write interface ③.

    ``covariates_table`` (DataFrame or CSV path, §1.8) must be given iff
    ``settings.covariates`` is non-empty. Returns the artifact read back from disk
    (so the returned object is exactly what was persisted).
    """
    settings = settings or ClassificationSettings()
    check_covariate_args(settings.covariates, covariates_table)
    run_id = run_id or default_run_id("clf")
    block_names = resolve_blocks(settings.blocks, settings.components,
                                 grouped=is_grouped_bundle(bundle_0), default=DEFAULT_BLOCKS)
    if settings.fc_ec_comparison:
        require_fc_ec_blocks(block_names, settings.components)
    motion = check_motion(settings.motion_covariate, settings.covariates,
                          analysis=CLASSIFICATION_ANALYSIS, run_id=run_id)

    blocks: dict[str, ClassificationBlockResults] = {}
    per_block_meta: dict[str, dict] = {}
    pooled_metrics: dict[str, dict] = {}
    p_perm_echo: dict[str, dict] = {}
    exclusion_echo: dict[str, dict] = {}
    designs: set[str] = set()

    for block in block_names:
        dataset, report = assemble_two_group(
            bundle_0, bundle_1, block, folder_labels=folder_labels
        )
        check_class_subjects(dataset.groups, dataset.y, n_splits=settings.n_splits,
                             labels=dict(enumerate(folder_labels)), what=f"block {block!r}")   # R122
        designs.add(detect_design(dataset.groups, dataset.y))
        if settings.covariates:
            dataset = attach_covariates(
                dataset, covariates_table, settings.covariates, folder_labels=folder_labels
            )

        build = _pipeline_builder(dataset, settings)
        result = cv_permutation_test(
            dataset,
            build,
            n_permutations=settings.n_permutations,
            seed=settings.seed,
            statistic="bac",
            n_splits=settings.n_splits,
        )
        observed = result.observed

        blocks[block] = ClassificationBlockResults(
            cv_folds=observed.fold_table,
            permnull=_permnull_table(result),
            features=_feature_table(dataset, observed),
        )

        per_block_meta[block] = {
            "n_subjects": int(np.unique(dataset.groups).size),
            "n_samples": int(dataset.n_samples),
            "n_features": int(dataset.n_features),
            "n_selected": int(min(settings.top_k, dataset.n_features)),
            "component": component_of(block),
        }
        pooled_metrics[block] = {m: observed.pooled[m] for m in _POOLED_METRICS}
        p_perm_echo[block] = {
            "bac": empirical_p(result.null_bac, observed.pooled["bac"]),
            "auc": empirical_p(result.null_auc, observed.pooled["auc"]),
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
        per_block_meta=per_block_meta,
        pooled_metrics=pooled_metrics,
        p_perm_echo=p_perm_echo,
        exclusion_echo=exclusion_echo,
        bundle_0=bundle_0,
        bundle_1=bundle_1,
        folder_labels=folder_labels,
    )

    path = write_results(results_root, run_id, manifest, blocks)
    if settings.fc_ec_comparison:
        compare_fc_ec(path)
    return read_results(path)


# --- per-block assembly ------------------------------------------------------

def _pipeline_builder(dataset, settings: ClassificationSettings):
    """Return a zero-arg callable that builds a fresh in-fold pipeline for ``dataset``.

    Bound to this block's P so ``top_k`` is clipped to the number of features (a
    filter can never ask for more features than exist). A new pipeline every call is
    what keeps folds and permutations independent (D11). With covariates set the
    :class:`ConfoundResidualizer` is the first step (D6), ahead of the reliability
    filter, scaler and estimator.
    """
    top_k = min(settings.top_k, dataset.n_features)
    model = settings.model
    C = settings.C
    criterion = settings.reliability_criterion
    standardize = settings.standardize
    adjust = bool(settings.covariates)

    def build() -> InFoldPipeline:
        steps = []
        if adjust:
            steps.append(ConfoundResidualizer())
        steps.append(ReliabilityFilter(criterion=criterion, top_k=top_k))
        if standardize:
            steps.append(SklearnStep(StandardScaler()))
        return InFoldPipeline(steps, make_model(model, C=C))

    return build


def _feature_table(dataset, observed) -> pd.DataFrame:
    """One block's per-feature table: feature_meta echo + selection_frequency + mean_coef."""
    fm = dataset.feature_meta
    out = pd.DataFrame(index=fm.index)
    for c in _META_COLS:                                   # feature_meta echo (D23)
        out[c] = fm[c]
    out["selection_frequency"] = observed.selection_frequency
    out["mean_coef"] = observed.mean_coef
    return out


def _permnull_table(result) -> pd.DataFrame:
    return pd.DataFrame(
        {"perm": np.arange(result.n_permutations),
         "bac": result.null_bac,
         "auc": result.null_auc},
        columns=list(CLASSIFICATION_PERMNULL_COLUMNS),
    )


# --- manifest ----------------------------------------------------------------

def _manifest(
    *, run_id, roi_set_label, design, settings, block_names, motion, per_block_meta, pooled_metrics,
    p_perm_echo, exclusion_echo, bundle_0, bundle_1, folder_labels,
) -> dict:
    return {
        "analysis": CLASSIFICATION_ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "roi_set_label": roi_set_label,
        "design": design,
        "model": settings.model,
        "blocks": list(block_names),
        **run_echo(settings.components, motion),
        "primary_block": PRIMARY_BLOCK,
        "comparison_block": COMPARISON_BLOCK,
        "n_permutations": settings.n_permutations,
        "cv": {"n_splits": settings.n_splits, "grouping": "subject"},
        "reliability_criterion": settings.reliability_criterion,
        "covariates": list(settings.covariates),
        "confound_adjustment": CONFOUND_ADJUSTMENT if settings.covariates else None,
        "fc_ec_comparison": settings.fc_ec_comparison,
        "per_block": per_block_meta,
        "pooled_metrics": pooled_metrics,
        "p_perm": p_perm_echo,
        "exclusion_report": exclusion_echo,
        "ec_symmetry": symmetry_summary(bundle_0, bundle_1, folder_labels),
        "source_bundles": {
            folder_labels[0]: dict(bundle_0.meta),
            folder_labels[1]: dict(bundle_1.meta),
        },
        "settings_echo": {
            "model": settings.model,
            "n_splits": settings.n_splits,
            "reliability_criterion": settings.reliability_criterion,
            "top_k": settings.top_k,
            "C": settings.C,
            "standardize": settings.standardize,
            "n_permutations": settings.n_permutations,
            "seed": settings.seed,
            "covariates": list(settings.covariates),
            "components": None if settings.components is None else list(settings.components),
            "motion_covariate": settings.motion_covariate,
            "fc_ec_comparison": settings.fc_ec_comparison,
        },
    }
