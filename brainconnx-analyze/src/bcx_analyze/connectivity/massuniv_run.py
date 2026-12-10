"""Mass-univariate vertical slice — the connectivity runner (interface ③ entry point).

The one place that knows about EC vs FC. Given two loaded bundles + a ROI-set
label + settings, it: assembles each feature block into an
:class:`~bcx_analyze.core.dataset.AnalysisDataset`
(:func:`~bcx_analyze.connectivity.features.assemble_two_group`); runs the generic
core (:func:`~bcx_analyze.core.massuniv.mass_univariate`,
:func:`~bcx_analyze.core.permutation.permutation_test`,
:func:`~bcx_analyze.core.reliability.per_condition_reliability`); echoes
``feature_meta`` into each per-feature table (D23 back-projection); assembles the
manifest; and writes interface ③ via :mod:`bcx_analyze.core.results`.

``ec_offdiag`` is the primary block, ``fc`` the comparison track (D12) — analysed
in parallel, never pooled (D14). The D15 pair blocks ``ec_asym`` / ``ec_sym`` run
through the same path by name (their ``feature_meta`` carries the same three
columns); every manifest echoes the per-folder EC symmetry summary
(:func:`~bcx_analyze.connectivity.features.symmetry_summary`) as ``"ec_symmetry"``.
Every stat is computed in the generic core; this module only wires blocks to it
and records provenance.

**Covariates (D6).** When ``settings.covariates`` names columns of a
``covariates_table`` (interface ① §1.8), each block's ``X`` is OLS-residualised
on them **once, on the full sample, before the test** — label-blind and with no
CV here, so there is no leakage concern. There is no automatic
adjusted-vs-unadjusted double run: run twice and let the manifest's
``"covariates"`` list tell the artifacts apart.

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

from bcx_analyze.connectivity._common import default_run_id, single_design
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
    check_covariate_args,
    check_motion,
)
from bcx_analyze.connectivity.features import (
    DEFAULT_FOLDER_LABELS,
    ExclusionReport,
    assemble_two_group,
    symmetry_summary,
)
from bcx_analyze.core.massuniv import (
    TEST_BY_DESIGN,
    MassUnivariateError,
    detect_design,
    mass_univariate,
)
from bcx_analyze.core.permutation import permutation_test
from bcx_analyze.core.reliability import per_condition_reliability
from bcx_analyze.core.results import BlockResults, Results, read_results, write_results

ANALYSIS = "mass_univariate_2group"
PRIMARY_BLOCK = "ec_offdiag"
COMPARISON_BLOCK = "fc"
DEFAULT_BLOCKS = (PRIMARY_BLOCK, COMPARISON_BLOCK)
_META_COLS = ("roi_source", "roi_target", "is_diagonal")


@dataclass(frozen=True)
class MassUnivSettings:
    """The frozen knobs for a mass-univariate run (echoed to the manifest)."""

    n_permutations: int = 10000
    fdr_alpha: float = 0.05
    seed: int = 0
    reliability_criterion: str = "icc_c"
    blocks: tuple[str, ...] | None = None          # None → DEFAULT_BLOCKS, or from components (D32)
    covariates: tuple[str, ...] = ()     # D6: columns of covariates_table to residualise on
    components: tuple[str, ...] | None = None      # D32 check-boxes: ec_offdiag / ec_self / fc
    motion_covariate: str | None = None            # D32: must also be in covariates; unset → MotionWarning
    fc_ec_comparison: bool = False                 # D32 fourth check-box: replay EC vs FC after the run


CONFOUND_ADJUSTMENT = "ols_residualization_pre_test"


def run_mass_univariate(
    bundle_0: RoiSetBundle,
    bundle_1: RoiSetBundle,
    roi_set_label: str,
    *,
    settings: MassUnivSettings | None = None,
    results_root: str | Path,
    run_id: str | None = None,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
    covariates_table=None,
) -> Results:
    """Run the mass-univariate slice over ``blocks`` and write interface ③.

    ``covariates_table`` (DataFrame or CSV path, §1.8) must be given iff
    ``settings.covariates`` is non-empty. Returns the artifact read back from disk
    (so the returned object is exactly what was persisted).
    """
    settings = settings or MassUnivSettings()
    check_covariate_args(settings.covariates, covariates_table)
    if settings.reliability_criterion != "icc_c":
        # Interface ③ pins the reported reliability to icc_c (the D25 disattenuation
        # input); other criteria (e.g. sem for the ML filter) are not part
        # of this artifact. Flag rather than silently mislabel the column.
        raise ValueError(
            "interface ③ pins reliability_icc_c; only reliability_criterion='icc_c' "
            f"is supported here, got {settings.reliability_criterion!r}"
        )
    run_id = run_id or default_run_id("mu")
    block_names = resolve_blocks(settings.blocks, settings.components,
                                 grouped=is_grouped_bundle(bundle_0), default=DEFAULT_BLOCKS)
    if settings.fc_ec_comparison:
        require_fc_ec_blocks(block_names, settings.components)
    motion = check_motion(settings.motion_covariate, settings.covariates,
                          analysis=ANALYSIS, run_id=run_id)

    blocks: dict[str, BlockResults] = {}
    per_block_meta: dict[str, dict] = {}
    exclusion_echo: dict[str, dict] = {}
    designs: set[str] = set()

    for block in block_names:
        dataset, report = assemble_two_group(
            bundle_0, bundle_1, block, folder_labels=folder_labels
        )
        designs.add(detect_design(dataset.groups, dataset.y))
        dataset = adjust_for_covariates(
            dataset, settings.covariates, covariates_table, folder_labels=folder_labels
        )

        # The permutation is the expensive step — run it once and feed both the
        # per-feature p-values and the persisted FWER null from the one result.
        try:
            stats = mass_univariate(dataset)
            perm = permutation_test(
                dataset, n_permutations=settings.n_permutations, seed=settings.seed
            )
        except MassUnivariateError as err:
            raise MassUnivariateError(f"block {block!r}: {err}") from err
        rel = _reliability_table(dataset, settings)

        blocks[block] = BlockResults(
            features=_feature_table(dataset, stats, perm, rel),
            permnull=_permnull_table(perm),
        )

        per_block_meta[block] = {
            "n_subjects": int(np.unique(dataset.groups).size),
            "n_samples": int(dataset.n_samples),
            "n_features": int(dataset.n_features),
            "component": component_of(block),
        }
        if rel.attrs.get("reliability_note"):                      # R113: one condition gave no ICC
            per_block_meta[block]["reliability_note"] = rel.attrs["reliability_note"]
        exclusion_echo[block] = asdict(report) if isinstance(report, ExclusionReport) else dict(report)

    design = single_design(designs)
    manifest = _manifest(
        run_id=run_id,
        roi_set_label=roi_set_label,
        design=design,
        settings=settings,
        block_names=block_names,
        motion=motion,
        per_block_meta=per_block_meta,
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

def _feature_table(dataset, stats, perm, rel) -> pd.DataFrame:
    """Assemble one block's per-feature interface-③ table (stats + meta echo)."""
    fm = dataset.feature_meta
    out = pd.DataFrame(index=fm.index)
    for c in _META_COLS:                                  # feature_meta echo (D23)
        out[c] = fm[c]
    for c in ("n_used", "mean_diff", "mean_diff_ci_low", "mean_diff_ci_high",
              "t", "df", "cohens_d", "p_unc", "p_fdr"):
        out[c] = stats[c]
    out["p_perm"] = pd.Series(perm.p_perm, index=perm.feature_ids)
    out["p_perm_fwer"] = pd.Series(perm.p_perm_fwer, index=perm.feature_ids)
    out["reliability_icc_c"] = rel["reliability_icc_c"]
    out["disattenuation_ceiling"] = rel["disattenuation_ceiling"]
    return out


def _reliability_table(dataset, settings: MassUnivSettings) -> pd.DataFrame:
    """Per-feature reliability + ceiling; all-NaN if the block has no split-half aux."""
    if "half1" in dataset.aux and "half2" in dataset.aux:
        return per_condition_reliability(dataset, settings.reliability_criterion)
    return pd.DataFrame(
        {"reliability_icc_c": np.nan, "disattenuation_ceiling": np.nan},
        index=dataset.feature_meta.index,
    )


def _permnull_table(perm) -> pd.DataFrame:
    return pd.DataFrame({
        "perm": np.arange(perm.n_permutations),
        "max_abs_t": perm.max_abs_t_null,
    })


# --- manifest ----------------------------------------------------------------

def _manifest(
    *, run_id, roi_set_label, design, settings, block_names, motion, per_block_meta,
    exclusion_echo, bundle_0, bundle_1, folder_labels,
) -> dict:
    return {
        "analysis": ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "roi_set_label": roi_set_label,
        "design": design,
        "test": TEST_BY_DESIGN[design],
        "blocks": list(block_names),
        **run_echo(settings.components, motion),
        "primary_block": PRIMARY_BLOCK,
        "comparison_block": COMPARISON_BLOCK,
        "n_permutations": settings.n_permutations,
        "mcc": {"fdr": "benjamini_hochberg", "fwer": "permutation_max_t"},
        "reliability_criterion": settings.reliability_criterion,
        "covariates": list(settings.covariates),
        "confound_adjustment": CONFOUND_ADJUSTMENT if settings.covariates else None,
        "fc_ec_comparison": settings.fc_ec_comparison,
        "per_block": per_block_meta,
        "exclusion_report": exclusion_echo,
        "ec_symmetry": symmetry_summary(bundle_0, bundle_1, folder_labels),
        "source_bundles": {
            folder_labels[0]: dict(bundle_0.meta),
            folder_labels[1]: dict(bundle_1.meta),
        },
        "settings_echo": {
            "n_permutations": settings.n_permutations,
            "fdr_alpha": settings.fdr_alpha,
            "seed": settings.seed,
            "reliability_criterion": settings.reliability_criterion,
            "covariates": list(settings.covariates),
            "components": None if settings.components is None else list(settings.components),
            "motion_covariate": settings.motion_covariate,
            "fc_ec_comparison": settings.fc_ec_comparison,
        },
    }
