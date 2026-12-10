"""bcx_analyze.connectivity — the connectivity adapter (the "particular" half).

Everything that knows about EC, FC and ROIs; the generic, feature-type-agnostic
harness lives in ``bcx_analyze.core``. What it holds:

- **Input:** the pipeline-1 Parquet bundle loader (``bundle``, interface ①), ROI-group
  averaging (``grouping``, D13), the subject tables — covariates (``covariates``,
  §1.8, D6) and the single-cohort outcome split (``outcome``).
- **Feature blocks:** ``features`` (EC off-diagonal / self, FC, the D15 pair blocks,
  the grouped blocks; two folders stacked as condition 0 and 1, effects = second −
  first) and the component check-boxes that pick them (``components``, D32).
- **Runners** (each writes one interface-③ artifact): mass-univariate
  (``massuniv_run``), NBS (``nbs`` + ``nbs_run``), classification (``classify_run``)
  and its tuning sweep (``tune_run``), PLSC (``plsc_run``), continuous regression
  (``regress_run``), cross-validated regression (``cvregress_run``), clustering
  (``cluster_run``), and the FC–EC comparison (``compare_run``).
- **Figures:** back-projection onto the connectivity matrix and the per-run figure set
  (``viz``).
"""

from bcx_analyze.connectivity.bundle import (
    BundleError,
    RoiSetBundle,
    discover_roi_sets,
    load_folder,
    load_roi_set,
    subset_bundle,
)
from bcx_analyze.connectivity.features import (
    BLOCKS,
    DEFAULT_FOLDER_LABELS,
    PAIR_BLOCKS,
    SELF_BLOCKS,
    WITHIN_BLOCKS,
    AssemblyWarning,
    BlockSpec,
    ExclusionReport,
    assemble_all_blocks,
    assemble_one_group,
    assemble_two_group,
    check_block_names,
    exclusion_field,
    pair_id,
    pair_transform,
    partition_columns,
    roi_pairs,
    symmetry_r,
    symmetry_stats,
    symmetry_summary,
)
from bcx_analyze.connectivity.grouping import (
    GroupingError,
    RoiGrouping,
    group_bundle,
    load_roi_groups,
)
from bcx_analyze.connectivity.components import (
    BLOCK_COMPONENT,
    COMPONENTS,
    ComponentError,
    blocks_for,
    component_of,
    resolve_blocks,
)
from bcx_analyze.connectivity.covariates import (
    CovariateError,
    MotionWarning,
    check_motion,
    adjust_for_covariates,
    align_table,
    attach_covariates,
    check_covariate_args,
    clustering_sidecar_path,
    load_covariates,
    match_subject_ids,
    read_clustering_sidecar,
)
from bcx_analyze.connectivity.outcome import (
    OutcomeError,
    OutcomeReport,
    OutcomeWarning,
    split_by_outcome,
)
from bcx_analyze.connectivity.cluster_run import run_clustering
from bcx_analyze.connectivity.compare_run import ComparisonSummary, compare_fc_ec
from bcx_analyze.connectivity.classify_run import (
    ClassificationSettings,
    run_classification,
)
from bcx_analyze.connectivity.massuniv_run import (
    MassUnivSettings,
    run_mass_univariate,
)
from bcx_analyze.connectivity.plsc_run import (
    PlscData,
    PlscSettings,
    dedupe_symmetric,
    plsc_dataset,
    run_plsc,
)
from bcx_analyze.connectivity.regress_run import (
    RegressionData,
    RegressionSettings,
    excluded_subjects,
    regression_dataset,
    retained_subjects,
    run_regression,
    run_regression_features,
)
from bcx_analyze.connectivity.cvregress_run import (
    CVRegressionData,
    CVRegressionSettings,
    cv_dataset,
    run_cv_regression_features,
)
from bcx_analyze.connectivity.nbs import NbsError, NbsResult, NbsWarning, nbs_test
from bcx_analyze.connectivity.nbs_run import NbsSettings, run_nbs
from bcx_analyze.connectivity.tune_run import (
    TuningSettings,
    run_classification_tuning,
)
from bcx_analyze.connectivity.viz import (
    FIGURES,
    FigureSpec,
    matrix_from_features,
    offered_figures,
    plot_bsr_bars,
    plot_coef_bars,
    plot_matrix,
    plot_nbs_component,
    plot_within_bars,
    render_run,
)

__all__ = [
    "ComparisonSummary",
    "compare_fc_ec",
    "BundleError",
    "RoiSetBundle",
    "discover_roi_sets",
    "load_folder",
    "load_roi_set",
    "subset_bundle",
    "BLOCKS",
    "DEFAULT_FOLDER_LABELS",
    "PAIR_BLOCKS",
    "SELF_BLOCKS",
    "WITHIN_BLOCKS",
    "AssemblyWarning",
    "BlockSpec",
    "ExclusionReport",
    "assemble_all_blocks",
    "assemble_one_group",
    "assemble_two_group",
    "check_block_names",
    "exclusion_field",
    "pair_id",
    "pair_transform",
    "partition_columns",
    "roi_pairs",
    "symmetry_r",
    "symmetry_stats",
    "symmetry_summary",
    "GroupingError",
    "RoiGrouping",
    "group_bundle",
    "load_roi_groups",
    "BLOCK_COMPONENT",
    "COMPONENTS",
    "ComponentError",
    "blocks_for",
    "component_of",
    "resolve_blocks",
    "CovariateError",
    "MotionWarning",
    "check_motion",
    "adjust_for_covariates",
    "align_table",
    "attach_covariates",
    "check_covariate_args",
    "load_covariates",
    "match_subject_ids",
    "clustering_sidecar_path",
    "read_clustering_sidecar",
    "OutcomeError",
    "OutcomeReport",
    "OutcomeWarning",
    "split_by_outcome",
    "run_clustering",
    "MassUnivSettings",
    "run_mass_univariate",
    "ClassificationSettings",
    "run_classification",
    "PlscData",
    "PlscSettings",
    "dedupe_symmetric",
    "plsc_dataset",
    "run_plsc",
    "RegressionData",
    "RegressionSettings",
    "excluded_subjects",
    "regression_dataset",
    "retained_subjects",
    "run_regression",
    "run_regression_features",
    "CVRegressionData",
    "CVRegressionSettings",
    "cv_dataset",
    "run_cv_regression_features",
    "NbsError",
    "NbsResult",
    "NbsWarning",
    "nbs_test",
    "NbsSettings",
    "run_nbs",
    "TuningSettings",
    "run_classification_tuning",
    "FIGURES",
    "FigureSpec",
    "matrix_from_features",
    "offered_figures",
    "plot_bsr_bars",
    "plot_coef_bars",
    "plot_matrix",
    "plot_nbs_component",
    "plot_within_bars",
    "render_run",
]
