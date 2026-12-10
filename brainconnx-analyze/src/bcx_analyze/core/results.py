"""Interface ③ — the results artifact (writer + reader).

A complete, self-sufficient, versioned serialization of one analysis run — any of
the layouts below, told apart by ``manifest["analysis"]`` — so visualization is a
cheap replayable stage that never re-runs the stats (``docs/results_format.md``).
Shape mirrors interface ①: Parquet tables + a JSON manifest.

```
<root>/<run_id>/                        # mass-univariate (§3.1–§3.4)
  manifest.json                 # provenance, settings echo, per-block N/P, schema_version
  features_<block>.parquet      # one row per feature (index = feature_id)
  permnull_<block>.parquet      # compact permutation null: perm, max_abs_t

<root>/<run_id>/                        # classification (§3.5)
  manifest.json                 # ...; manifest["analysis"] tells the block types apart
  cv_folds_<block>.parquet      # one row per CV fold: metrics + fold sizes
  permnull_<block>.parquet      # CV-level null: perm, bac, auc
  features_<block>.parquet      # one row per feature: meta echo + selection_frequency + mean_coef

<root>/<run_id>/                        # NBS (§3.6, D17)
  manifest.json                 # analysis = "nbs_2group"
  components_<block>.parquet    # one row per observed component (+ p_fwer)
  permnull_<block>.parquet      # component-level null: perm, max_stat
  edges_<block>.parquet         # one row per edge (index = feature_id): t, suprathreshold, component_id

<root>/<run_id>/                        # classification tuning (§3.7, D27)
  manifest.json                 # analysis = "classification_tuning"
  sweep_<block>.parquet         # one row per (top_k, C) grid point: pooled OOF metrics (optimistic curve)
  nested_folds_<block>.parquet  # one row per OUTER fold: chosen setting + held-out metrics (honest)

<root>/<run_id>/                        # clustering (§3.9, D3) — one set per run, no block suffix
  manifest.json                 # analysis = "clustering"
  assignments.parquet           # one row per retained subject: subject_id, cluster, silhouette_sample
  sweep.parquet                 # one row per K: silhouette, inertia, bootstrap ARI + consensus
  consensus.parquet             # the chosen K's [n, n] co-assignment matrix (subject_id column + one column per id)

<root>/<run_id>/                        # PLS correlation (§3.10, D2)
  manifest.json                 # analysis = "plsc"; manifest["mode"] = "task" | "behavioural"
  lvs_<block>.parquet           # one row per retained LV: singular value, % covariance, p_perm
  saliences_<block>.parquet     # LONG: one row per (feature, LV): meta echo + salience + BSR + reliability
  scores_<block>.parquet        # one row per (sample row, LV): brain score
  design_<block>.parquet        # task: per (LV, condition) design salience/score + CI;
                                # behavioural: per (LV, stratum, Y column) behaviour salience + LV corr + CI
  permnull_<block>.parquet      # LONG: one row per (permutation, LV): permuted singular value

<root>/<run_id>/                        # continuous regression (§3.12, D33)
  manifest.json                 # analysis = "regression_continuous"
  features_<block>.parquet      # one row per feature: meta echo + b, t, df, partial_r, p values, reliability
  permnull_<block>.parquet      # perm, max_abs_t (the block's max-T null)
  families.parquet              # one row per (family, block, feature): family-wise BH-on-p_perm + max-T
  permnull_family_<name>.parquet  # perm, max_abs_t (the family's max-T null)

<root>/<run_id>/                        # cross-validated regression (§3.13, D35)
  manifest.json                 # analysis = "regression_cv"
  cv_metrics_<block>.parquet    # one row per (outcome, repeat): pooled out-of-fold R², r, MAE
  cv_summary_<block>.parquet    # one row per outcome: mean-over-repeats R² + p_perm, p_perm_family
  cv_folds_<block>.parquet      # one row per (outcome, repeat, outer fold): the tuned setting
  permnull_<block>.parquet      # LONG: one row per (permutation, outcome): mean-over-repeats R²
  features_<block>.parquet      # LONG: one row per (feature, outcome): weight, Haufe pattern, selection
  predictions_<block>.parquet   # one row per (outcome, repeat, person): out-of-fold prediction
```

This module is generic: it serializes whatever blocks it is handed and keys
nothing to connectivity. The adapter runners (``connectivity/*_run.py``, one per
analysis) build the manifest and the per-block tables and call
:func:`write_results`; the pinned interface-③ column sets (below) are enforced
here so a malformed table cannot be persisted. Extra columns are allowed.

Eight block dataclasses coexist under one schema version: :class:`BlockResults`
(mass-univariate), :class:`ClassificationBlockResults` (ML),
:class:`NbsBlockResults` (NBS), :class:`TuningBlockResults` (classification
tuning), :class:`ClusteringResults` (subject clustering — not a feature
block: one per run, stored under the key ``"clustering"``),
:class:`PlscBlockResults` (PLS correlation), :class:`RegressionBlockResults`
(continuous regression, whose cross-block correction families travel separately
as :class:`RegressionFamilies` → :attr:`Results.families`) and
:class:`CVRegressionBlockResults` (cross-validated regression). :func:`write_results`
dispatches on the dataclass; :func:`read_results` dispatches on
``manifest["analysis"]``. The mass-univariate contract
(``FEATURE_COLUMNS``, ``PERMNULL_COLUMNS``) is unchanged — the later block types
*extend*, never replace it.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.core.clustering import SWEEP_COLUMNS as CLUSTER_SWEEP_COLUMNS
from bcx_analyze.core.cvregress import FOLD_COLUMNS as CVR_FOLD_COLUMNS
from bcx_analyze.core.cvregress import METRIC_COLUMNS as CVR_METRIC_COLUMNS
from bcx_analyze.core.cvregress import NULL_COLUMNS as CVR_NULL_COLUMNS
from bcx_analyze.core.cvregress import SUMMARY_COLUMNS as CVR_SUMMARY_COLUMNS
from bcx_analyze.core.provenance import code_provenance
from bcx_analyze.core.tuning import NESTED_FOLD_COLUMNS, SWEEP_COLUMNS

SCHEMA_VERSION = "1"            # the "code" key is additive: still "1"
SCHEMA_VERSION_KEY = "schema_version"   # stamped by write_results only (R141)
CODE_KEY = "code"               # manifest["code"] = code_provenance(), stamped by write_results only
FEATURE_ID = "feature_id"

# Pinned interface-③ per-feature columns (§3.2; the other analyses extend, never replace).
FEATURE_COLUMNS: tuple[str, ...] = (
    "roi_source", "roi_target", "is_diagonal",
    "n_used",
    "mean_diff", "mean_diff_ci_low", "mean_diff_ci_high",
    "t", "df", "cohens_d",
    "p_unc", "p_fdr", "p_perm", "p_perm_fwer",
    "reliability_icc_c", "disattenuation_ceiling",
)
PERMNULL_COLUMNS: tuple[str, ...] = ("perm", "max_abs_t")

# The mass-univariate analysis label (§3.1). read_results also reads a manifest with no
# "analysis" key as mass-univariate (artifacts written before the key existed).
MASSUNIV_ANALYSIS = "mass_univariate_2group"

# The classification analysis label carried in the manifest (§3.5). Readers
# dispatch on it.
CLASSIFICATION_ANALYSIS = "classification_2group"

# Pinned classification per-block columns (§3.5). feature_meta echoed first
# (D23 back-projection), then the two ML per-feature summaries.
CLASSIFICATION_FEATURE_COLUMNS: tuple[str, ...] = (
    "roi_source", "roi_target", "is_diagonal",
    "selection_frequency", "mean_coef",
)
CV_FOLD_COLUMNS: tuple[str, ...] = (
    "fold_id", "n_train", "n_test", "n_selected",
    "acc", "sensitivity", "specificity", "bac", "auc",
)
CLASSIFICATION_PERMNULL_COLUMNS: tuple[str, ...] = ("perm", "bac", "auc")

# The NBS analysis label (§3.6, D17). Component-level FWER; the per-edge
# table carries the observed t and the component membership for back-projection.
NBS_ANALYSIS = "nbs_2group"
NBS_COMPONENT_COLUMNS: tuple[str, ...] = (
    "component_id", "n_edges", "n_nodes", "extent", "intensity", "statistic", "p_fwer",
)
NBS_PERMNULL_COLUMNS: tuple[str, ...] = ("perm", "max_stat")
NBS_EDGE_COLUMNS: tuple[str, ...] = (
    "roi_source", "roi_target", "t", "suprathreshold", "component_id",
)

# The classification-tuning analysis label (D27). The two tables' pinned columns
# are owned by ``core.tuning`` (SWEEP_COLUMNS, NESTED_FOLD_COLUMNS) and enforced
# here at the write boundary.
TUNING_ANALYSIS = "classification_tuning"

# The clustering analysis label (§3.9, D3). Subject-level, not
# feature-level: one ClusteringResults per run, under CLUSTERING_KEY in
# ``Results.blocks``; its files carry no block suffix. The sweep columns are
# owned by ``core.clustering``.
CLUSTERING_ANALYSIS = "clustering"
CLUSTERING_KEY = "clustering"
SUBJECT_ID = "subject_id"
ASSIGNMENT_COLUMNS: tuple[str, ...] = (SUBJECT_ID, "cluster", "silhouette_sample")

# The PLS-correlation analysis label (§3.10, D2). Two modes share the
# layout; only the design table's columns differ (manifest["mode"] says which).
# The saliences / permnull tables are LONG (one row per LV), so feature_id is a
# column there, not the index.
PLSC_ANALYSIS = "plsc"
PLSC_MODES: tuple[str, ...] = ("task", "behavioural")
PLSC_LV_COLUMNS: tuple[str, ...] = ("lv", "singular_value", "pct_covariance", "p_perm")
PLSC_SALIENCE_COLUMNS: tuple[str, ...] = (
    FEATURE_ID, "lv", "roi_source", "roi_target", "is_diagonal",
    "salience", "bsr", "boot_se", "reliability_icc_c",
)
PLSC_SCORE_COLUMNS: tuple[str, ...] = ("row", SUBJECT_ID, "condition", "lv", "brain_score")
PLSC_DESIGN_COLUMNS: dict[str, tuple[str, ...]] = {
    "task": ("lv", "condition", "n_rows", "design_salience", "design_score", "ci_lo", "ci_hi"),
    "behavioural": ("lv", "stratum", "y_column", "n_rows", "behaviour_salience", "lv_corr",
                    "ci_lo", "ci_hi"),
}
PLSC_PERMNULL_COLUMNS: tuple[str, ...] = ("perm", "lv", "singular_value")
PLSC_TABLES: tuple[str, ...] = ("lvs", "saliences", "scores", "design", "permnull")

# The continuous-regression analysis label (§3.12). Per block a features_
# table (feature_meta echo first) + the block's max-T null in permnull_ (the
# mass-univariate PERMNULL_COLUMNS); per run one families.parquet + one
# permnull_family_<name>.parquet per correction family.
REGRESSION_ANALYSIS = "regression_continuous"
REGRESSION_FEATURE_COLUMNS: tuple[str, ...] = (
    "roi_source", "roi_target", "is_diagonal",
    "n_used",
    "b", "t", "df", "partial_r",
    "p_unc", "p_fdr", "p_perm", "p_perm_fdr", "p_perm_fwer",
    "reliability_icc_c", "disattenuation_ceiling",
)
REGRESSION_FAMILY_COLUMNS: tuple[str, ...] = (
    "family", "block", FEATURE_ID, "t", "partial_r", "p_perm", "p_perm_fdr_family", "p_perm_fwer_family",
)
FAMILY_TABLE = "families"
FAMILY_NULL_PREFIX = "permnull_family_"

# The cross-validated regression analysis label (§3.13). Per block six tables; the metric,
# summary, fold and null columns are owned by ``core.cvregress``. features_ and predictions_
# are LONG (one row per outcome), so feature_id / subject_id are columns, not the index.
CVREGRESSION_ANALYSIS = "regression_cv"
CVREGRESSION_FEATURE_COLUMNS: tuple[str, ...] = (
    FEATURE_ID, "outcome", "roi_source", "roi_target", "is_diagonal",
    "mean_weight", "haufe_pattern", "selection_frequency", "reliability_icc_c",
)
CVREGRESSION_PREDICTION_COLUMNS: tuple[str, ...] = (
    SUBJECT_ID, "outcome", "repeat", "fold_id", "y_target", "y_pred", "y_train_mean",
)
CVREGRESSION_TABLES: dict[str, tuple[str, ...]] = {
    "cv_metrics": CVR_METRIC_COLUMNS, "cv_summary": CVR_SUMMARY_COLUMNS, "cv_folds": CVR_FOLD_COLUMNS,
    "permnull": CVR_NULL_COLUMNS, "features": CVREGRESSION_FEATURE_COLUMNS,
    "predictions": CVREGRESSION_PREDICTION_COLUMNS,
}


# Every label read_results reads (R143); anything else is refused.
KNOWN_ANALYSES: tuple[str, ...] = (
    MASSUNIV_ANALYSIS, CLASSIFICATION_ANALYSIS, NBS_ANALYSIS, TUNING_ANALYSIS, CLUSTERING_ANALYSIS,
    PLSC_ANALYSIS, REGRESSION_ANALYSIS, CVREGRESSION_ANALYSIS,
)


class ResultsError(Exception):
    """A results artifact is malformed on write or unreadable on read."""


@dataclass
class BlockResults:
    """One mass-univariate feature block's serialized tables."""

    features: pd.DataFrame   # index = feature_id; FEATURE_COLUMNS (+ optional extras)
    permnull: pd.DataFrame   # columns = PERMNULL_COLUMNS


@dataclass
class ClassificationBlockResults:
    """One classification feature block's serialized tables (§3.5).

    ``cv_folds`` is one row per CV fold (metrics + fold sizes), ``permnull`` the
    CV-level permutation null (pooled ``bac``/``auc`` per permutation), and
    ``features`` one row per feature (``feature_meta`` echo + ``selection_frequency``
    + ``mean_coef``, indexed by ``feature_id``).
    """

    cv_folds: pd.DataFrame       # columns = CV_FOLD_COLUMNS
    permnull: pd.DataFrame       # columns = CLASSIFICATION_PERMNULL_COLUMNS
    features: pd.DataFrame       # index = feature_id; CLASSIFICATION_FEATURE_COLUMNS (+ extras)


@dataclass
class NbsBlockResults:
    """One NBS feature block's serialized tables (§3.6, D17).

    ``components`` is one row per observed component (``NBS_COMPONENT_COLUMNS``,
    with the component-level ``p_fwer``), ``permnull`` the component-level null
    (``max_stat`` per permutation), and ``edges`` one row per edge indexed by
    ``feature_id`` (``NBS_EDGE_COLUMNS``: meta echo, observed ``t``, the
    ``suprathreshold`` flag and the ``component_id`` — −1 for edges in none).
    """

    components: pd.DataFrame     # columns ⊇ NBS_COMPONENT_COLUMNS
    permnull: pd.DataFrame       # columns = NBS_PERMNULL_COLUMNS
    edges: pd.DataFrame          # index = feature_id; NBS_EDGE_COLUMNS (+ extras)


@dataclass
class TuningBlockResults:
    """One classification-tuning feature block's serialized tables (D27).

    ``sweep`` is one row per ``(top_k, C)`` grid point — the pooled out-of-fold
    metrics of a plain CV at that fixed setting (``SWEEP_COLUMNS``; optimistic if
    its maximum is read as an accuracy). ``nested_folds`` is one row per OUTER
    fold of the nested CV (``NESTED_FOLD_COLUMNS``): the setting the inner CV
    chose, its inner BAC, and the held-out metrics of the refit pipeline — the
    honest tuned procedure.
    """

    sweep: pd.DataFrame          # columns ⊇ SWEEP_COLUMNS
    nested_folds: pd.DataFrame   # columns ⊇ NESTED_FOLD_COLUMNS


@dataclass
class ClusteringResults:
    """A clustering run's serialized tables (§3.9, D3).

    ``assignments`` is one row per retained subject (``ASSIGNMENT_COLUMNS``;
    ``subject_id`` as a string), ``sweep`` one row per K tried
    (``core.clustering.SWEEP_COLUMNS``), and ``consensus`` the chosen K's
    ``[n, n]`` bootstrap co-assignment matrix, indexed and columned by the same
    string subject ids as ``assignments``, in the same order.
    """

    assignments: pd.DataFrame    # columns ⊇ ASSIGNMENT_COLUMNS
    sweep: pd.DataFrame          # columns ⊇ core.clustering.SWEEP_COLUMNS
    consensus: pd.DataFrame      # index = columns = subject_id (str)


@dataclass
class PlscBlockResults:
    """One PLSC feature block's serialized tables (§3.10, D2).

    ``lvs`` one row per retained LV (``PLSC_LV_COLUMNS``; ``lv`` counts from 1);
    ``saliences`` one row per (feature, LV) with the ``feature_meta`` echo, the
    brain salience, its bootstrap ratio and SE, and ``reliability_icc_c``;
    ``scores`` one row per (sample row, LV); ``design`` the design (task) or
    behaviour (behavioural) side per LV with its CI; ``permnull`` the permuted
    singular values, one row per (permutation, LV). ``mode`` picks the design
    table's pinned columns; it is not written separately (the manifest carries it).
    """

    mode: str                    # "task" | "behavioural"
    lvs: pd.DataFrame
    saliences: pd.DataFrame
    scores: pd.DataFrame
    design: pd.DataFrame
    permnull: pd.DataFrame


@dataclass
class RegressionBlockResults:
    """One continuous-regression feature block's tables (§3.12).

    ``features`` is one row per feature indexed by ``feature_id``
    (``REGRESSION_FEATURE_COLUMNS``: the ``feature_meta`` echo, ``n_used``, the
    full-model ``b`` / ``t`` / ``df`` / ``partial_r``, ``p_unc`` and its BH
    ``p_fdr``, the Freedman–Lane ``p_perm`` with its BH ``p_perm_fdr`` and max-T
    ``p_perm_fwer`` within the block, ``reliability_icc_c`` and
    ``disattenuation_ceiling``); ``permnull`` the block's max-|t| null
    (``PERMNULL_COLUMNS``).
    """

    features: pd.DataFrame       # index = feature_id; REGRESSION_FEATURE_COLUMNS (+ extras)
    permnull: pd.DataFrame       # columns = PERMNULL_COLUMNS


@dataclass
class RegressionFamilies:
    """A regression run's cross-block correction families (``RegressionSettings.families``).

    ``table`` is one row per (family, block, feature) with the family-wise
    ``p_perm_fdr_family`` (BH on ``p_perm`` over the family's features) and
    ``p_perm_fwer_family`` (max-T over them) — ``REGRESSION_FAMILY_COLUMNS`` +
    extras; ``nulls`` maps a family name to its max-|t| null (``PERMNULL_COLUMNS``).
    """

    table: pd.DataFrame
    nulls: dict[str, pd.DataFrame]


@dataclass
class CVRegressionBlockResults:
    """One cross-validated regression feature block's tables (§3.13).

    ``cv_metrics`` one row per (outcome, repeat) — pooled out-of-fold ``r2`` / ``r`` /
    ``mae``; ``cv_summary`` one row per outcome — the mean-over-repeats R² (the statistic)
    with ``p_perm`` and ``p_perm_family``; ``cv_folds`` one row per (outcome, repeat, outer
    fold) — the setting the inner CV chose; ``permnull`` one row per (permutation, outcome);
    ``features`` one row per (feature, outcome) — ``mean_weight``, ``haufe_pattern``,
    ``selection_frequency``, ``reliability_icc_c``; ``predictions`` one row per (outcome,
    repeat, person) — person-level, so it stays under the results root. Every table is
    plain columns (no index); the pinned sets are ``CVREGRESSION_TABLES``.
    """

    cv_metrics: pd.DataFrame
    cv_summary: pd.DataFrame
    cv_folds: pd.DataFrame
    permnull: pd.DataFrame
    features: pd.DataFrame
    predictions: pd.DataFrame


@dataclass
class Results:
    """A loaded results artifact (``families``: regression runs only, else None)."""

    run_id: str
    manifest: dict
    blocks: dict[str, BlockResults]
    path: Path
    families: RegressionFamilies | None = None


# --- write -------------------------------------------------------------------

def write_results(
    root: str | Path,
    run_id: str,
    manifest: dict,
    blocks: dict[
        str,
        BlockResults | ClassificationBlockResults | NbsBlockResults | TuningBlockResults
        | ClusteringResults | PlscBlockResults | RegressionBlockResults | CVRegressionBlockResults,
    ],
    families: RegressionFamilies | None = None,
) -> Path:
    """Write ``<root>/<run_id>/`` and return its path.

    Validates each block against its pinned schema before writing, so the
    interface-③ contract holds at the boundary. Dispatches on the block dataclass:
    :class:`BlockResults` → mass-univariate tables; :class:`ClassificationBlockResults`
    → classification tables; :class:`NbsBlockResults` → NBS tables;
    :class:`TuningBlockResults` → tuning tables; :class:`ClusteringResults` →
    the clustering tables (at most one, under ``CLUSTERING_KEY``);
    :class:`PlscBlockResults` → the PLSC tables; :class:`RegressionBlockResults`
    → the continuous-regression tables, with ``families`` (regression only)
    written as ``families.parquet`` + one ``permnull_family_<name>.parquet`` each;
    :class:`CVRegressionBlockResults` → the cross-validated regression tables.

    ``<root>/<run_id>/`` must not exist yet: writing into an existing run folder is a
    :class:`ResultsError` (the old run's tables would stay beside the new manifest). A
    write that fails part-way (e.g. a table that breaks its pinned schema) removes the
    folder it created.

    ``run_id`` names one folder directly under ``root``: an empty id, ``.``, ``..``, an
    absolute path or an id holding a path separator is a :class:`ResultsError`, raised
    before anything is written (R140).

    Every manifest gets ``"code"`` = :func:`~bcx_analyze.core.provenance.code_provenance`
    (package version, git commit, dirty flag) — the code that wrote the run — and
    ``"schema_version"``. A caller-supplied ``"code"`` or ``"schema_version"`` key is an
    error, never overwritten.

    The manifest is written as strict JSON: every NaN / ±inf in it, at any depth and
    numpy scalars and arrays included, is written as ``null`` (:func:`json_safe`), and
    the serialiser refuses any non-finite number left over (R142).
    """
    _check_run_id(run_id)
    for key, what in ((CODE_KEY, "code provenance"), (SCHEMA_VERSION_KEY, "the interface-③ schema version")):
        if key in manifest:
            raise ResultsError(f"manifest key {key!r} is stamped by write_results ({what}); "
                               "the caller must not supply it")
    n_clust = sum(isinstance(b, ClusteringResults) for b in blocks.values())
    if n_clust and (n_clust != 1 or not isinstance(blocks.get(CLUSTERING_KEY), ClusteringResults)):
        raise ResultsError(
            f"a clustering artifact holds exactly one ClusteringResults under the key "
            f"{CLUSTERING_KEY!r}, got keys {list(blocks)}"
        )
    if families is not None:
        if not blocks or not all(isinstance(b, RegressionBlockResults) for b in blocks.values()):
            raise ResultsError("families are written only with regression blocks (RegressionBlockResults)")
        _validate_families(families, blocks)
    out = Path(root) / run_id
    Path(root).mkdir(parents=True, exist_ok=True)
    try:
        out.mkdir()                     # never into an existing run folder (R104)
    except FileExistsError:
        raise ResultsError(
            f"run folder {out} already exists; a run never writes into another run's folder "
            "(its tables and manifest would mix). Choose another run_id, or move or delete "
            "that folder first"
        ) from None

    try:
        for name, block in blocks.items():
            if isinstance(block, ClassificationBlockResults):
                _write_classification_block(out, name, block)
            elif isinstance(block, NbsBlockResults):
                _write_nbs_block(out, name, block)
            elif isinstance(block, TuningBlockResults):
                _write_tuning_block(out, name, block)
            elif isinstance(block, ClusteringResults):
                _write_clustering(out, block)
            elif isinstance(block, PlscBlockResults):
                _write_plsc_block(out, name, block)
            elif isinstance(block, RegressionBlockResults):
                _write_regression_block(out, name, block)
            elif isinstance(block, CVRegressionBlockResults):
                _write_cvregression_block(out, name, block)
            else:
                _write_massuniv_block(out, name, block)

        if families is not None:
            families.table.to_parquet(out / f"{FAMILY_TABLE}.parquet", index=False)
            for fam, null in families.nulls.items():
                null.to_parquet(out / f"{FAMILY_NULL_PREFIX}{fam}.parquet", index=False)

        manifest = json_safe({SCHEMA_VERSION_KEY: SCHEMA_VERSION, **manifest, CODE_KEY: code_provenance()})
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=_json_default, allow_nan=False))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)   # a failed write leaves no half-written run folder
        raise
    return out


def _write_massuniv_block(out: Path, name: str, block: BlockResults) -> None:
    _validate_features(name, block.features)
    _validate_permnull(name, block.permnull)
    # feature_id lives in the index; write it as a column for a portable,
    # index-metadata-independent round-trip.
    feats = block.features.copy()
    feats.index = feats.index.rename(FEATURE_ID)
    feats.reset_index().to_parquet(out / f"features_{name}.parquet", index=False)
    block.permnull.to_parquet(out / f"permnull_{name}.parquet", index=False)


def _write_classification_block(out: Path, name: str, block: ClassificationBlockResults) -> None:
    _validate_classification_features(name, block.features)
    _validate_cv_folds(name, block.cv_folds)
    _validate_classification_permnull(name, block.permnull)
    feats = block.features.copy()
    feats.index = feats.index.rename(FEATURE_ID)
    feats.reset_index().to_parquet(out / f"features_{name}.parquet", index=False)
    block.cv_folds.to_parquet(out / f"cv_folds_{name}.parquet", index=False)
    block.permnull.to_parquet(out / f"permnull_{name}.parquet", index=False)


def _write_nbs_block(out: Path, name: str, block: NbsBlockResults) -> None:
    _validate_nbs_components(name, block.components)
    _validate_nbs_permnull(name, block.permnull)
    _validate_nbs_edges(name, block.edges)
    edges = block.edges.copy()
    edges.index = edges.index.rename(FEATURE_ID)
    edges.reset_index().to_parquet(out / f"edges_{name}.parquet", index=False)
    block.components.to_parquet(out / f"components_{name}.parquet", index=False)
    block.permnull.to_parquet(out / f"permnull_{name}.parquet", index=False)


def _write_tuning_block(out: Path, name: str, block: TuningBlockResults) -> None:
    _validate_sweep(name, block.sweep)
    _validate_nested_folds(name, block.nested_folds)
    block.sweep.to_parquet(out / f"sweep_{name}.parquet", index=False)
    block.nested_folds.to_parquet(out / f"nested_folds_{name}.parquet", index=False)


def _write_clustering(out: Path, block: ClusteringResults) -> None:
    _validate_clustering(block)
    block.assignments.to_parquet(out / "assignments.parquet", index=False)
    block.sweep.to_parquet(out / "sweep.parquet", index=False)
    cons = block.consensus.copy()
    cons.index = cons.index.rename(SUBJECT_ID)
    cons.columns = cons.columns.rename(None)
    cons.reset_index().to_parquet(out / "consensus.parquet", index=False)


def _write_plsc_block(out: Path, name: str, block: PlscBlockResults) -> None:
    _validate_plsc(name, block)
    for table in PLSC_TABLES:
        getattr(block, table).to_parquet(out / f"{table}_{name}.parquet", index=False)


def _write_regression_block(out: Path, name: str, block: RegressionBlockResults) -> None:
    if name.startswith("family_"):
        raise ResultsError(f"block name {name!r} would collide with the permnull_family_ files")
    missing = [c for c in REGRESSION_FEATURE_COLUMNS if c not in block.features.columns]
    if missing:
        raise ResultsError(f"features_{name}: missing pinned columns {missing}")
    if block.features.index.name not in (FEATURE_ID, None):
        raise ResultsError(f"features_{name}: index must be the feature_id, got {block.features.index.name!r}")
    _validate_permnull(name, block.permnull)
    feats = block.features.copy()
    feats.index = feats.index.rename(FEATURE_ID)
    feats.reset_index().to_parquet(out / f"features_{name}.parquet", index=False)
    block.permnull.to_parquet(out / f"permnull_{name}.parquet", index=False)


def _write_cvregression_block(out: Path, name: str, block: CVRegressionBlockResults) -> None:
    for table, cols in CVREGRESSION_TABLES.items():
        frame = getattr(block, table)
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ResultsError(f"{table}_{name}: missing pinned columns {missing}")
    for table in CVREGRESSION_TABLES:
        getattr(block, table).to_parquet(out / f"{table}_{name}.parquet", index=False)


def _validate_families(families: RegressionFamilies, blocks: dict) -> None:
    table = families.table
    missing = [c for c in REGRESSION_FAMILY_COLUMNS if c not in table.columns]
    if missing:
        raise ResultsError(f"{FAMILY_TABLE}: missing pinned columns {missing}")
    names = list(dict.fromkeys(table["family"].astype(str)))
    if sorted(names) != sorted(families.nulls):
        raise ResultsError(f"{FAMILY_TABLE}: families {names} do not match the nulls {sorted(families.nulls)}")
    unknown = sorted(set(table["block"].astype(str)) - set(blocks))
    if unknown:
        raise ResultsError(f"{FAMILY_TABLE}: block(s) {unknown} are not in the artifact")
    for fam, null in families.nulls.items():
        if list(null.columns) != list(PERMNULL_COLUMNS):
            raise ResultsError(f"{FAMILY_NULL_PREFIX}{fam}: columns must be {list(PERMNULL_COLUMNS)}, "
                               f"got {list(null.columns)}")


def _validate_plsc(name: str, block: PlscBlockResults) -> None:
    if block.mode not in PLSC_MODES:
        raise ResultsError(f"plsc block {name!r}: mode must be one of {PLSC_MODES}, got {block.mode!r}")
    pinned = {
        "lvs": PLSC_LV_COLUMNS, "saliences": PLSC_SALIENCE_COLUMNS, "scores": PLSC_SCORE_COLUMNS,
        "design": PLSC_DESIGN_COLUMNS[block.mode], "permnull": PLSC_PERMNULL_COLUMNS,
    }
    for table, cols in pinned.items():
        df = getattr(block, table)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ResultsError(f"{table}_{name}: missing pinned columns {missing}")
    lvs = sorted(block.lvs["lv"].astype(int))
    if lvs != list(range(1, len(lvs) + 1)):
        raise ResultsError(f"lvs_{name}: lv must be 1..L, got {lvs}")
    for table in ("saliences", "scores", "design", "permnull"):
        extra = set(getattr(block, table)["lv"].astype(int)) - set(lvs)
        if extra:
            raise ResultsError(f"{table}_{name}: lv values {sorted(extra)} are not in lvs_{name}")


def _validate_clustering(block: ClusteringResults) -> None:
    missing = [c for c in ASSIGNMENT_COLUMNS if c not in block.assignments.columns]
    if missing:
        raise ResultsError(f"assignments: missing pinned columns {missing}")
    missing = [c for c in CLUSTER_SWEEP_COLUMNS if c not in block.sweep.columns]
    if missing:
        raise ResultsError(f"sweep: missing pinned columns {missing}")
    ids = [str(i) for i in block.assignments[SUBJECT_ID]]
    cons = block.consensus
    if [str(i) for i in cons.index] != ids or [str(c) for c in cons.columns] != ids:
        raise ResultsError(
            "consensus: index and columns must be the assignments' subject ids, in order"
        )


def _validate_features(name: str, features: pd.DataFrame) -> None:
    missing = [c for c in FEATURE_COLUMNS if c not in features.columns]
    if missing:
        raise ResultsError(f"features_{name}: missing pinned columns {missing}")
    if features.index.name not in (FEATURE_ID, None):
        # index carries feature ids; a stray non-feature index is a wiring bug.
        raise ResultsError(
            f"features_{name}: index must be the feature_id, got {features.index.name!r}"
        )


def _validate_permnull(name: str, permnull: pd.DataFrame) -> None:
    if list(permnull.columns) != list(PERMNULL_COLUMNS):
        raise ResultsError(
            f"permnull_{name}: columns must be {list(PERMNULL_COLUMNS)}, "
            f"got {list(permnull.columns)}"
        )


def _validate_classification_features(name: str, features: pd.DataFrame) -> None:
    missing = [c for c in CLASSIFICATION_FEATURE_COLUMNS if c not in features.columns]
    if missing:
        raise ResultsError(f"features_{name}: missing pinned columns {missing}")
    if features.index.name not in (FEATURE_ID, None):
        raise ResultsError(
            f"features_{name}: index must be the feature_id, got {features.index.name!r}"
        )


def _validate_cv_folds(name: str, cv_folds: pd.DataFrame) -> None:
    missing = [c for c in CV_FOLD_COLUMNS if c not in cv_folds.columns]
    if missing:
        raise ResultsError(f"cv_folds_{name}: missing pinned columns {missing}")


def _validate_classification_permnull(name: str, permnull: pd.DataFrame) -> None:
    if list(permnull.columns) != list(CLASSIFICATION_PERMNULL_COLUMNS):
        raise ResultsError(
            f"permnull_{name}: columns must be {list(CLASSIFICATION_PERMNULL_COLUMNS)}, "
            f"got {list(permnull.columns)}"
        )


def _validate_nbs_components(name: str, components: pd.DataFrame) -> None:
    missing = [c for c in NBS_COMPONENT_COLUMNS if c not in components.columns]
    if missing:
        raise ResultsError(f"components_{name}: missing pinned columns {missing}")


def _validate_nbs_permnull(name: str, permnull: pd.DataFrame) -> None:
    if list(permnull.columns) != list(NBS_PERMNULL_COLUMNS):
        raise ResultsError(
            f"permnull_{name}: columns must be {list(NBS_PERMNULL_COLUMNS)}, "
            f"got {list(permnull.columns)}"
        )


def _validate_nbs_edges(name: str, edges: pd.DataFrame) -> None:
    missing = [c for c in NBS_EDGE_COLUMNS if c not in edges.columns]
    if missing:
        raise ResultsError(f"edges_{name}: missing pinned columns {missing}")
    if edges.index.name not in (FEATURE_ID, None):
        raise ResultsError(
            f"edges_{name}: index must be the feature_id, got {edges.index.name!r}"
        )


def _validate_sweep(name: str, sweep: pd.DataFrame) -> None:
    missing = [c for c in SWEEP_COLUMNS if c not in sweep.columns]
    if missing:
        raise ResultsError(f"sweep_{name}: missing pinned columns {missing}")


def _validate_nested_folds(name: str, nested_folds: pd.DataFrame) -> None:
    missing = [c for c in NESTED_FOLD_COLUMNS if c not in nested_folds.columns]
    if missing:
        raise ResultsError(f"nested_folds_{name}: missing pinned columns {missing}")


def _check_run_id(run_id) -> None:
    """A run id names one plain folder under the results root (R140)."""
    rid = run_id if isinstance(run_id, str) else None
    bad = (rid is None or rid.strip() == "" or rid in (".", "..")
           or "/" in rid or "\\" in rid or Path(rid).is_absolute()
           or Path(rid).name != rid or "\0" in rid)
    if bad:
        raise ResultsError(
            f"run_id {run_id!r} is not a plain folder name: a run id names one folder directly under "
            "the results root (not empty, not '.' or '..', no path separator, not an absolute path)"
        )


def json_safe(obj):
    """Plain-JSON copy of ``obj``: NaN / ±inf → ``None`` at any depth (JSON has no NaN).

    Recurses into dicts (keys kept as they are), lists, tuples and numpy arrays;
    numpy scalars become Python scalars. Every other value is returned unchanged
    (``json.dumps``' ``default`` handles the rest). :func:`write_results` applies it
    to every manifest (R142); ``cluster_run`` used its own copy before 0.1.0.
    """
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON-serializable: {type(obj).__name__}")


# --- read --------------------------------------------------------------------

def read_results(results_dir: str | Path) -> Results:
    """Load a results directory written by :func:`write_results`.

    Dispatches on ``manifest["analysis"]`` — mass-univariate runs carry
    :class:`BlockResults`, classification runs :class:`ClassificationBlockResults`,
    NBS runs :class:`NbsBlockResults`, tuning runs :class:`TuningBlockResults`,
    clustering runs one :class:`ClusteringResults` under ``CLUSTERING_KEY``, PLSC
    runs :class:`PlscBlockResults`, continuous-regression runs
    :class:`RegressionBlockResults` (with the correction families in
    :attr:`Results.families`) and cross-validated regression runs
    :class:`CVRegressionBlockResults`.

    An ``"analysis"`` label this reader does not know, or a ``"schema_version"``
    other than ``"1"``, is a :class:`ResultsError` (R143). A manifest with no
    ``"analysis"`` key reads as mass-univariate and one with no ``"schema_version"``
    reads as version 1 (artifacts from early builds); artifacts written before the
    ``"code"`` key existed read unchanged. A ``null`` in the manifest stands for a
    NaN / inf (R142).
    """
    d = Path(results_dir)
    man_path = d / "manifest.json"
    if not man_path.is_file():
        raise ResultsError(f"no manifest.json in {d}")
    manifest = json.loads(man_path.read_text())
    if not isinstance(manifest, dict):
        raise ResultsError(f"{man_path}: the manifest is not a JSON object")
    version = manifest.get(SCHEMA_VERSION_KEY, SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise ResultsError(f"{man_path}: schema_version {version!r}; this reader reads "
                           f"schema_version {SCHEMA_VERSION!r} (or a manifest without one)")
    analysis = manifest.get("analysis", MASSUNIV_ANALYSIS)
    if analysis not in KNOWN_ANALYSES:
        raise ResultsError(f"{man_path}: unknown analysis {analysis!r}; this reader reads "
                           f"{list(KNOWN_ANALYSES)} (a manifest without \"analysis\" reads as "
                           f"{MASSUNIV_ANALYSIS!r})")

    if manifest.get("analysis") == CLASSIFICATION_ANALYSIS:
        blocks = _read_classification_blocks(d)
    elif manifest.get("analysis") == NBS_ANALYSIS:
        blocks = _read_nbs_blocks(d)
    elif manifest.get("analysis") == TUNING_ANALYSIS:
        blocks = _read_tuning_blocks(d)
    elif manifest.get("analysis") == CLUSTERING_ANALYSIS:
        blocks = _read_clustering(d)
    elif manifest.get("analysis") == PLSC_ANALYSIS:
        blocks = _read_plsc_blocks(d, manifest.get("mode"))
    elif manifest.get("analysis") == CVREGRESSION_ANALYSIS:
        blocks = _read_cvregression_blocks(d)
    elif manifest.get("analysis") == REGRESSION_ANALYSIS:
        blocks, families = _read_regression(d)
        return Results(run_id=manifest.get("run_id", d.name), manifest=manifest, blocks=blocks,
                       path=d, families=families)
    else:
        blocks = _read_massuniv_blocks(d)

    return Results(
        run_id=manifest.get("run_id", d.name),
        manifest=manifest,
        blocks=blocks,
        path=d,
    )


def _read_massuniv_blocks(d: Path) -> dict[str, BlockResults]:
    blocks: dict[str, BlockResults] = {}
    for fp in sorted(d.glob("features_*.parquet")):
        name = fp.name[len("features_"):-len(".parquet")]
        features = pd.read_parquet(fp).set_index(FEATURE_ID)
        permnull_path = d / f"permnull_{name}.parquet"
        if not permnull_path.is_file():
            raise ResultsError(f"features_{name} present but permnull_{name} missing in {d}")
        permnull = pd.read_parquet(permnull_path)
        blocks[name] = BlockResults(features=features, permnull=permnull)
    return blocks


def _read_classification_blocks(d: Path) -> dict[str, ClassificationBlockResults]:
    blocks: dict[str, ClassificationBlockResults] = {}
    for fp in sorted(d.glob("cv_folds_*.parquet")):
        name = fp.name[len("cv_folds_"):-len(".parquet")]
        cv_folds = pd.read_parquet(fp)
        feat_path = d / f"features_{name}.parquet"
        perm_path = d / f"permnull_{name}.parquet"
        if not feat_path.is_file():
            raise ResultsError(f"cv_folds_{name} present but features_{name} missing in {d}")
        if not perm_path.is_file():
            raise ResultsError(f"cv_folds_{name} present but permnull_{name} missing in {d}")
        features = pd.read_parquet(feat_path).set_index(FEATURE_ID)
        permnull = pd.read_parquet(perm_path)
        blocks[name] = ClassificationBlockResults(
            cv_folds=cv_folds, permnull=permnull, features=features
        )
    return blocks


def _read_nbs_blocks(d: Path) -> dict[str, NbsBlockResults]:
    blocks: dict[str, NbsBlockResults] = {}
    for fp in sorted(d.glob("components_*.parquet")):
        name = fp.name[len("components_"):-len(".parquet")]
        components = pd.read_parquet(fp)
        perm_path = d / f"permnull_{name}.parquet"
        edge_path = d / f"edges_{name}.parquet"
        if not perm_path.is_file():
            raise ResultsError(f"components_{name} present but permnull_{name} missing in {d}")
        if not edge_path.is_file():
            raise ResultsError(f"components_{name} present but edges_{name} missing in {d}")
        permnull = pd.read_parquet(perm_path)
        edges = pd.read_parquet(edge_path).set_index(FEATURE_ID)
        blocks[name] = NbsBlockResults(components=components, permnull=permnull, edges=edges)
    return blocks


def _read_tuning_blocks(d: Path) -> dict[str, TuningBlockResults]:
    blocks: dict[str, TuningBlockResults] = {}
    for fp in sorted(d.glob("sweep_*.parquet")):
        name = fp.name[len("sweep_"):-len(".parquet")]
        sweep = pd.read_parquet(fp)
        nested_path = d / f"nested_folds_{name}.parquet"
        if not nested_path.is_file():
            raise ResultsError(f"sweep_{name} present but nested_folds_{name} missing in {d}")
        nested_folds = pd.read_parquet(nested_path)
        blocks[name] = TuningBlockResults(sweep=sweep, nested_folds=nested_folds)
    return blocks


def _read_plsc_blocks(d: Path, mode) -> dict[str, PlscBlockResults]:
    if mode not in PLSC_MODES:
        raise ResultsError(f"plsc manifest in {d} has mode {mode!r}; expected one of {PLSC_MODES}")
    blocks: dict[str, PlscBlockResults] = {}
    for fp in sorted(d.glob("lvs_*.parquet")):
        name = fp.name[len("lvs_"):-len(".parquet")]
        tables = {}
        for table in PLSC_TABLES:
            path = d / f"{table}_{name}.parquet"
            if not path.is_file():
                raise ResultsError(f"lvs_{name} present but {table}_{name} missing in {d}")
            tables[table] = pd.read_parquet(path)
        blocks[name] = PlscBlockResults(mode=mode, **tables)
    return blocks


def _read_cvregression_blocks(d: Path) -> dict[str, CVRegressionBlockResults]:
    blocks: dict[str, CVRegressionBlockResults] = {}
    for fp in sorted(d.glob("cv_summary_*.parquet")):
        name = fp.name[len("cv_summary_"):-len(".parquet")]
        tables = {}
        for table in CVREGRESSION_TABLES:
            path = d / f"{table}_{name}.parquet"
            if not path.is_file():
                raise ResultsError(f"cv_summary_{name} present but {table}_{name} missing in {d}")
            tables[table] = pd.read_parquet(path)
        blocks[name] = CVRegressionBlockResults(**tables)
    return blocks


def _read_regression(d: Path) -> tuple[dict[str, RegressionBlockResults], RegressionFamilies | None]:
    blocks: dict[str, RegressionBlockResults] = {}
    for fp in sorted(d.glob("features_*.parquet")):
        name = fp.name[len("features_"):-len(".parquet")]
        perm_path = d / f"permnull_{name}.parquet"
        if not perm_path.is_file():
            raise ResultsError(f"features_{name} present but permnull_{name} missing in {d}")
        blocks[name] = RegressionBlockResults(features=pd.read_parquet(fp).set_index(FEATURE_ID),
                                              permnull=pd.read_parquet(perm_path))
    fam_path = d / f"{FAMILY_TABLE}.parquet"
    if not fam_path.is_file():
        return blocks, None
    table = pd.read_parquet(fam_path)
    nulls = {}
    for fam in dict.fromkeys(table["family"].astype(str)):
        p = d / f"{FAMILY_NULL_PREFIX}{fam}.parquet"
        if not p.is_file():
            raise ResultsError(f"{FAMILY_TABLE} lists family {fam!r} but {p.name} is missing in {d}")
        nulls[fam] = pd.read_parquet(p)
    return blocks, RegressionFamilies(table=table, nulls=nulls)


def _read_clustering(d: Path) -> dict[str, ClusteringResults]:
    paths = {name: d / f"{name}.parquet" for name in ("assignments", "sweep", "consensus")}
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise ResultsError(f"clustering artifact in {d} is missing {missing}")
    consensus = pd.read_parquet(paths["consensus"]).set_index(SUBJECT_ID)
    return {
        CLUSTERING_KEY: ClusteringResults(
            assignments=pd.read_parquet(paths["assignments"]),
            sweep=pd.read_parquet(paths["sweep"]),
            consensus=consensus,
        )
    }
