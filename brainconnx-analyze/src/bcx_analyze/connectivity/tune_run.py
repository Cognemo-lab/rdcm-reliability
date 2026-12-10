"""Classification tuning — the connectivity runner (interface ③, D27).

Mirrors :mod:`bcx_analyze.connectivity.classify_run`, one layer over the generic
tuning core. The classification runner was first built with a reliability
filter fixed at ``top_k=500`` (a placeholder, never tuned) and L2 logistic
regression at ``C=1.0``. This runner asks "how many features, how
much regularisation" per feature block in two ways:

1. an **outer sweep** (:func:`~bcx_analyze.core.tuning.sweep_cv`) — the plain
   CV once per ``(top_k, C)`` grid point, tabulated. A diagnostic curve; its best
   row is **optimistic** (selected by looking at the test folds) and the manifest
   names it ``sweep_best`` accordingly;
2. **nested CV** (:func:`~bcx_analyze.core.tuning.nested_cv`) — the grid point is
   chosen by an inner CV over each outer fold's train rows only, refit, and
   scored on the outer test fold. ``nested_pooled`` is the honest accuracy of the
   tuned procedure; ``nested_choices`` shows how stable the choice was.

Per block the in-fold pipeline is the classification runner's, parameterised:
[``ConfoundResidualizer`` when covariates are set (D6) →]
``ReliabilityFilter(criterion, top_k)`` → optional ``StandardScaler`` →
``make_model(model, C=C)``, rebuilt fresh per fold, per grid point and per inner
fold. ``reference_fixed`` echoes the sweep row at the old placeholder setting
(``top_k = min(500, P)``, ``C = 1.0``) so runs at the placeholder are directly comparable.

**No permutation test** runs on the nested path in this slice — it would re-run
the whole nested search per permutation. The manifest says so (``permutation:
null``). ``ec_offdiag`` is the primary block, ``fc`` the comparison track (D12);
pair blocks (D15) run by name; the manifest echoes ``ec_symmetry`` as the other
runners do.

**Components and motion (D32).** ``settings.components`` (check-boxes
``ec_offdiag`` / ``ec_self`` / ``fc``) picks the blocks via
:func:`~bcx_analyze.connectivity.components.resolve_blocks`; ``None`` keeps the
``blocks`` behaviour. ``settings.motion_covariate`` names the motion column
(also in ``covariates``); unset → one :class:`~bcx_analyze.connectivity.covariates.MotionWarning`
per run and ``motion_adjusted: false`` in the manifest. Never a gate. The grid
is clipped to the block's P (``make_grid``), so a K-feature ``ec_self_group``
block sweeps ``top_k`` up to K.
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
from bcx_analyze.core.infold import InFoldPipeline, ReliabilityFilter, SklearnStep
from bcx_analyze.core.massuniv import detect_design
from bcx_analyze.core.models import make_model
from bcx_analyze.core.reliability import check_ml_criterion
from bcx_analyze.core.results import (
    TUNING_ANALYSIS,
    Results,
    TuningBlockResults,
    read_results,
    write_results,
)
from bcx_analyze.core.tuning import make_grid, nested_cv, sweep_cv

PRIMARY_BLOCK = "ec_offdiag"
COMPARISON_BLOCK = "fc"
DEFAULT_BLOCKS = (PRIMARY_BLOCK, COMPARISON_BLOCK)
CONFOUND_ADJUSTMENT = "ols_residualization_in_fold"
_POOLED_METRICS = ("acc", "sensitivity", "specificity", "bac", "auc")

# The original placeholder setting (classify_run.ClassificationSettings' first defaults) the
# sweep is compared against: top_k=500 clipped to the block's P, C=1.0.
REFERENCE_TOP_K = 500
REFERENCE_C = 1.0

SWEEP_NOTE = (
    "sweep_best is OPTIMISTIC: every grid point was scored on the same outer test "
    "folds, so the maximum was selected by looking at test data. Report "
    "nested_pooled as the accuracy of the tuned procedure."
)
PERMUTATION_NOTE = (
    "the nested path is not permutation-tested in this slice (it would re-run the "
    "whole nested search per permutation); use run_classification at the chosen "
    "setting for a permutation p"
)


@dataclass(frozen=True)
class TuningSettings:
    """The frozen knobs for a tuning run (echoed to the manifest)."""

    model: str = "logreg"
    top_k_grid: tuple[int | None, ...] = (25, 50, 100, 250, 500, 1000, 2000, None)
    C_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    n_splits: int = 5                 # outer folds — unpaired designs only (paired → LOSO)
    n_splits_inner: int = 5           # inner GroupKFold folds, both designs
    select_by: str = "bac"
    reliability_criterion: str = "sem_rel"   # "sem_rel" (default) | "sem" (lower = kept; D8)
    standardize: bool = True
    seed: int = 0
    covariates: tuple[str, ...] = ()  # D6: columns of covariates_table to residualise on
    blocks: tuple[str, ...] | None = None          # None → DEFAULT_BLOCKS, or from components (D32)
    components: tuple[str, ...] | None = None      # D32 check-boxes: ec_offdiag / ec_self / fc
    motion_covariate: str | None = None            # D32: must also be in covariates; unset → MotionWarning

    def __post_init__(self):
        check_ml_criterion(self.reliability_criterion)   # "sem_rel" | "sem" (R120)


def run_classification_tuning(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle,
    roi_set_label: str,
    *,
    settings: TuningSettings | None = None,
    results_root: str | Path,
    run_id: str | None = None,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
    covariates_table=None,
) -> Results:
    """Run the sweep + nested CV over ``blocks`` and write interface ③.

    ``covariates_table`` (DataFrame or CSV path, §1.8) must be given iff
    ``settings.covariates`` is non-empty. Returns the artifact read back from disk
    (so the returned object is exactly what was persisted).
    """
    settings = settings or TuningSettings()
    check_covariate_args(settings.covariates, covariates_table)
    run_id = run_id or default_run_id("tune")
    block_names = resolve_blocks(settings.blocks, settings.components,
                                 grouped=is_grouped_bundle(bundle_0), default=DEFAULT_BLOCKS)
    motion = check_motion(settings.motion_covariate, settings.covariates,
                          analysis=TUNING_ANALYSIS, run_id=run_id)

    blocks: dict[str, TuningBlockResults] = {}
    per_block_meta: dict[str, dict] = {}
    sweep_best: dict[str, dict] = {}
    nested_pooled: dict[str, dict] = {}
    nested_choices: dict[str, dict] = {}
    reference_fixed: dict[str, dict | None] = {}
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

        grid = make_grid(settings.top_k_grid, settings.C_grid, dataset.n_features)
        build_for = _pipeline_builder_for(settings)

        sweep = sweep_cv(dataset, build_for, grid, n_splits=settings.n_splits)
        nested = nested_cv(
            dataset, build_for, grid,
            n_splits_outer=settings.n_splits,
            n_splits_inner=settings.n_splits_inner,
            select_by=settings.select_by,
        )

        blocks[block] = TuningBlockResults(sweep=sweep, nested_folds=nested.fold_table)
        per_block_meta[block] = {
            "n_subjects": int(np.unique(dataset.groups).size),
            "n_samples": int(dataset.n_samples),
            "n_features": int(dataset.n_features),
            "n_grid_points": int(len(grid)),
            "component": component_of(block),
        }
        sweep_best[block] = _sweep_best(sweep)
        nested_pooled[block] = {m: float(nested.pooled[m]) for m in _POOLED_METRICS}
        nested_choices[block] = _json_choices(nested.choices)
        reference_fixed[block] = _reference_row(sweep, dataset.n_features)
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
        sweep_best=sweep_best,
        nested_pooled=nested_pooled,
        nested_choices=nested_choices,
        reference_fixed=reference_fixed,
        exclusion_echo=exclusion_echo,
        bundle_0=bundle_0,
        bundle_1=bundle_1,
        folder_labels=folder_labels,
    )

    write_results(results_root, run_id, manifest, blocks)
    return read_results(Path(results_root) / run_id)


# --- per-block assembly ------------------------------------------------------

def _pipeline_builder_for(settings: TuningSettings):
    """Return ``build_for(params) -> zero-arg pipeline builder`` for the tuning core.

    The parameterised twin of ``classify_run._pipeline_builder``: one grid point
    in, a fresh-pipeline factory out. ``params["top_k"]`` is already clipped to
    the block's P by :func:`~bcx_analyze.core.tuning.make_grid`. With covariates
    set the :class:`ConfoundResidualizer` is the first step (D6), so it is refit
    inside every inner fold too.
    """
    model = settings.model
    criterion = settings.reliability_criterion
    standardize = settings.standardize
    adjust = bool(settings.covariates)

    def build_for(params):
        top_k = int(params["top_k"])
        C = float(params["C"])

        def build() -> InFoldPipeline:
            steps = []
            if adjust:
                steps.append(ConfoundResidualizer())
            steps.append(ReliabilityFilter(criterion=criterion, top_k=top_k))
            if standardize:
                steps.append(SklearnStep(StandardScaler()))
            return InFoldPipeline(steps, make_model(model, C=C))

        return build

    return build_for


def _sweep_best(sweep: pd.DataFrame) -> dict:
    """The sweep row with the highest pooled BAC (ties → first row = smallest top_k)."""
    bac = sweep["bac"].to_numpy(dtype=float)
    i = int(np.nanargmax(bac)) if np.isfinite(bac).any() else 0
    row = sweep.iloc[i]
    return {
        "top_k": int(row["top_k"]),
        "C": float(row["C"]),
        "bac": float(row["bac"]),
        "auc": float(row["auc"]),
    }


def _reference_row(sweep: pd.DataFrame, n_features: int) -> dict | None:
    """The sweep row at the original placeholder (``min(500, P)``, 1.0), or ``None``."""
    top_k = min(REFERENCE_TOP_K, n_features)
    hit = sweep[(sweep["top_k"] == top_k) & (sweep["C"] == REFERENCE_C)]
    if hit.empty:
        return None
    row = hit.iloc[0]
    return {c: (int(row[c]) if c in ("top_k", "n_folds") else float(row[c]))
            for c in sweep.columns}


def _json_choices(choices: dict) -> dict:
    """``{"top_k": {str(value): count}, "C": {...}}`` — JSON object keys are strings."""
    return {name: {str(k): int(v) for k, v in counts.items()}
            for name, counts in choices.items()}


# --- manifest ----------------------------------------------------------------

def _manifest(
    *, run_id, roi_set_label, design, settings, block_names, motion, per_block_meta, sweep_best,
    nested_pooled, nested_choices, reference_fixed, exclusion_echo,
    bundle_0, bundle_1, folder_labels,
) -> dict:
    return {
        "analysis": TUNING_ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "roi_set_label": roi_set_label,
        "design": design,
        "blocks": list(block_names),
        **run_echo(settings.components, motion),
        "primary_block": PRIMARY_BLOCK,
        "comparison_block": COMPARISON_BLOCK,
        "model": settings.model,
        "cv": {
            "n_splits_outer": settings.n_splits,
            "n_splits_inner": settings.n_splits_inner,
            "grouping": "subject",
            "inner_splitter": "GroupKFold",
        },
        "select_by": settings.select_by,
        "reliability_criterion": settings.reliability_criterion,
        "grid": {
            "top_k_grid": list(settings.top_k_grid),
            "C_grid": list(settings.C_grid),
        },
        "per_block": per_block_meta,
        "sweep_best": sweep_best,
        "sweep_note": SWEEP_NOTE,
        "nested_pooled": nested_pooled,
        "nested_choices": nested_choices,
        "reference_fixed": reference_fixed,
        "reference_setting": {"top_k": REFERENCE_TOP_K, "C": REFERENCE_C,
                              "note": "top_k clipped to the block's P, as classify_run does"},
        "permutation": None,
        "permutation_note": PERMUTATION_NOTE,
        "covariates": list(settings.covariates),
        "confound_adjustment": CONFOUND_ADJUSTMENT if settings.covariates else None,
        "exclusion_report": exclusion_echo,
        "ec_symmetry": symmetry_summary(bundle_0, bundle_1, folder_labels),
        "source_bundles": {
            folder_labels[0]: dict(bundle_0.meta),
            folder_labels[1]: dict(bundle_1.meta),
        },
        "settings_echo": {
            "model": settings.model,
            "top_k_grid": list(settings.top_k_grid),
            "C_grid": list(settings.C_grid),
            "n_splits": settings.n_splits,
            "n_splits_inner": settings.n_splits_inner,
            "select_by": settings.select_by,
            "reliability_criterion": settings.reliability_criterion,
            "standardize": settings.standardize,
            "seed": settings.seed,
            "covariates": list(settings.covariates),
            "blocks": list(block_names),
            "components": None if settings.components is None else list(settings.components),
            "motion_covariate": settings.motion_covariate,
        },
    }
