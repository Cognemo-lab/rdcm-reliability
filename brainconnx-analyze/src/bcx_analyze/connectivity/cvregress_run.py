"""Cross-validated regression — the connectivity runner (results format §3.13, ``analysis="regression_cv"``).

How well does a whole feature pattern PREDICT a continuous per-person outcome out of
sample? (D35.) The in-sample twin, "which features are associated", is continuous
regression (:mod:`bcx_analyze.connectivity.regress_run`); this runner sits beside its
derived-features entry point and takes the same inputs, except the permutation ``schedule``
(its permutations are drawn from ``settings.seed``). The engine is the generic
:func:`~bcx_analyze.core.cvregress.cv_ridge` (its docstring has the method).

- **Input** — :func:`run_cv_regression_features` takes the in-sample
  :func:`~bcx_analyze.connectivity.regress_run.run_regression_features` inputs bar ``schedule``:
  ``features = {block: DataFrame indexed by subject id}`` (one row per person; several rows
  per person — long format — is refused in v1), ``halves`` (icc_c beside each feature;
  required by ``screening="reliability"``), ``definitions``, ``feature_meta``, the
  ``subject_table`` with the outcome column(s), ``covariates_table``. The container checks,
  the subject-table join and the Option B listwise drop are the in-sample runner's
  (``per_block.<block>.dropped`` / ``retained`` mean the same; a person missing ANY outcome is dropped, so every outcome of a
  family is analysed on the same people); a derived feature must be finite and vary.
- **Outcomes** — ``settings.outcomes``: one or more numeric columns. Several form a family:
  one person permutation moves all of them, and ``p_perm_family`` is the max-statistic
  family-wise p (≥ each outcome's ``p_perm``). Each outcome passes the in-sample runner's
  outcome checks (not constant, not two-valued).
- **Covariates** — removed from the features inside every fit (``ConfoundResidualizer``,
  betas from the training slice; never sees the outcome). ``adjust_outcome=True`` also
  removes them from the outcome in-fold (betas from the training outcome only); the
  manifest records which question was answered.
- **Model** — kernel ridge after standardization (and optional screening), the penalty
  (and k) tuned by an inner grouped K-fold inside each outer training part; outer grouped
  K-fold repeated with different seeded shuffles; whole-pipeline permutation test on the
  mean-over-repeats R² with the same folds.
- **Output** (under ``results_root``; never inside a repo): ``cv_metrics_``, ``cv_summary_``,
  ``cv_folds_``, ``permnull_``, ``features_`` (weights, Haufe patterns, selection frequency,
  icc_c — descriptive only) and ``predictions_`` (person level) per block, plus the manifest
  (settings, all seeds, ``code`` provenance, ``dropped`` / ``retained``, the chosen settings per
  fold, outcome stats). :func:`~bcx_analyze.core.results.read_results` reads it back.

Results format §3.13.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity.components import run_echo
from bcx_analyze.connectivity.covariates import align_table, check_covariate_args, check_motion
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
from bcx_analyze.core.cvregress import (
    DEFAULT_ALPHA_GRID,
    DEFAULT_TOP_K_GRID,
    CVRegressionError,
    CVRidgeConfig,
    CVRidgeResult,
    cv_ridge,
)
from bcx_analyze.core.dataset import AnalysisDataset, subset_dataset
from bcx_analyze.core.reliability import check_ml_criterion
from bcx_analyze.core.results import (
    CVREGRESSION_ANALYSIS,
    CVREGRESSION_FEATURE_COLUMNS,
    CVREGRESSION_PREDICTION_COLUMNS,
    CVRegressionBlockResults,
    Results,
    read_results,
    write_results,
)

ANALYSIS = CVREGRESSION_ANALYSIS
CONFOUND_ADJUSTMENT = "ols_residualization_in_fold"
MODEL = ("ridge (L2) regression in kernel form on in-fold standardized features (optional in-fold "
         "screening); penalty lambda = alpha * trace(K_train) / n_train = alpha * the number of "
         "standardized features entering the ridge; alpha (and top_k) chosen by an inner grouped K-fold "
         "on each outer training part (pooled inner squared error; ties: smaller top_k, then larger alpha)")
PERMUTATION = ("whole-pipeline: one person permutation per draw moves every outcome column — the outcome rows "
               "themselves without covariates, the Freedman-Lane-style null fitted + residual[pi] on "
               "[1, covariates] (all analysed persons) with covariates (see permutation_null) — and the "
               "whole nested CV is re-run on the same fold assignments; statistic = "
               "mean-over-repeats out-of-fold R^2; p = (1 + #{null >= observed}) / (n_perm + 1); "
               "p_perm_family against the per-permutation max over the outcomes")
R2_NOTE = ("R^2 = 1 - sum((y - y_pred)^2) / sum((y - y_train_mean)^2), pooled over a repeat's outer folds, "
           "y_train_mean = the mean training target of the fold that held the person out: predicting the "
           "training mean scores exactly 0, and R^2 < 0 is worse than that")
INTERPRETATION_NOTE = ("features_: descriptive only, not tests. mean_weight = the ridge weight in standardized "
                       "units averaged over the outer fits of every repeat (0 where the fit's screen dropped "
                       "the feature); haufe_pattern = the training-slice covariance of each standardized "
                       "feature with the model's fitted prediction, averaged likewise (Haufe et al. 2014; "
                       "read this, not the weights, as 'what the prediction reflects'); selection_frequency "
                       "= the fraction of outer fits whose chosen screen kept the feature (1 without screening)")


@dataclass(frozen=True)
class CVRegressionSettings:
    """The frozen knobs of a cross-validated regression run (echoed to the manifest)."""

    outcomes: tuple[str, ...] = ()                       # numeric columns of subject_table; >1 = a family
    covariates: tuple[str, ...] = ()                     # removed from X in-fold (and from y if adjust_outcome)
    motion_covariate: str | None = None                  # D32: must also be in covariates; unset → MotionWarning
    adjust_outcome: bool = False                         # also regress the covariates out of y in-fold
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID   # relative ridge penalties (13, log-spaced 1e-3..1e3)
    screening: str | None = None                         # None | "univariate" | "reliability"
    top_k_grid: tuple[int | None, ...] = DEFAULT_TOP_K_GRID  # screening budgets (None = every feature)
    reliability_criterion: str = "sem_rel"               # the ReliabilityFilter's: "sem_rel" (default) | "sem" (D8)
    n_splits: int = 5                                    # outer folds
    n_repeats: int = 10                                  # outer shuffles
    n_splits_inner: int = 5                              # inner folds (tuning)
    n_permutations: int = 1000
    seed: int = 0                                        # folds (SeedSequence) and the permutation schedule

    def __post_init__(self):
        check_ml_criterion(self.reliability_criterion)   # "sem_rel" | "sem" (R127)


@dataclass
class CVRegressionData:
    """One block exactly as the CV sees it (after the listwise drop)."""

    block: str
    dataset: AnalysisDataset          # X, groups (subject ids), confounds = the covariates, aux halves
    Y: np.ndarray                     # [n, m] the outcomes on the retained rows
    reliability: pd.Series            # reliability_icc_c by feature_id
    dropped: dict
    outcome_stats: dict               # {outcome: stats}

    @property
    def subject_ids(self) -> list[str]:
        return [str(s) for s in self.dataset.groups]


def run_cv_regression_features(
    features: Mapping[str, pd.DataFrame],
    *,
    halves: Mapping[str, tuple[pd.DataFrame, pd.DataFrame] | None],
    settings: CVRegressionSettings,
    subject_table,
    definitions: Mapping,
    results_root: str | Path,
    run_id: str | None = None,
    covariates_table=None,
    feature_meta: Mapping[str, pd.DataFrame] | None = None,
    label: str = "cohort",
    roi_set_label: str | None = None,
) -> Results:
    """The ③ cross-validated regression artifact (§3.13) for per-subject features (module docstring).

    The inputs mean what they mean for
    :func:`~bcx_analyze.connectivity.regress_run.run_regression_features` (same checks), with
    ``settings`` a :class:`CVRegressionSettings`. ``covariates_table`` (DataFrame or CSV path,
    §1.8) must be given iff ``settings.covariates`` is non-empty; it may be the same table as
    ``subject_table``. Returns the artifact read back from disk.
    """
    block_names = check_features(features, halves, definitions, feature_meta)
    _check_settings(settings, label, subject_table, covariates_table)
    if settings.screening == "reliability":
        missing = [b for b in block_names if halves[b] is None]
        if missing:
            raise ValueError(f"screening='reliability' needs split halves for every block; none for {missing}")
    config = CVRidgeConfig(
        alpha_grid=tuple(float(a) for a in settings.alpha_grid), screening=settings.screening,
        top_k_grid=tuple(settings.top_k_grid), reliability_criterion=settings.reliability_criterion,
        adjust_outcome=settings.adjust_outcome, n_splits=settings.n_splits, n_repeats=settings.n_repeats,
        n_splits_inner=settings.n_splits_inner, seed=settings.seed,
    )
    run_id = run_id or default_run_id("cvr")
    motion = check_motion(settings.motion_covariate, settings.covariates, analysis=ANALYSIS, run_id=run_id)

    tables: dict[str, CVRegressionBlockResults] = {}
    per_block: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    plans: dict[str, CVRidgeResult] = {}
    for block in block_names:
        t0 = time.perf_counter()
        ds = derived_dataset(block, features[block], halves[block], (feature_meta or {}).get(block), label)
        d = cv_dataset(ds, block, settings=settings, label=label, subject_table=subject_table,
                       covariates_table=covariates_table)
        check_derived_values(d)
        try:
            res = cv_ridge(d.dataset, d.Y, config=config, n_permutations=settings.n_permutations,
                           outcomes=settings.outcomes)
        except CVRegressionError as err:
            raise CVRegressionError(f"block {block!r}: {err}") from err
        plans[block] = res
        tables[block] = _tables(d, res)
        summary[block] = {row["outcome"]: {k: row[k] for k in ("r2_mean", "r2_sd", "r_mean", "mae_mean",
                                                                  "p_perm", "p_perm_family")}
                          for row in res.summary.to_dict("records")}
        per_block[block] = {
            "n_subjects": len(d.subject_ids),
            "n_samples": len(d.subject_ids),
            "n_features": int(d.dataset.n_features),
            "n_confounds": 0 if d.dataset.confounds is None else int(d.dataset.confounds.shape[1]),
            "fc_deduplicated": False,
            "dropped": d.dropped,
            "retained": d.subject_ids,
            "outcome": d.outcome_stats,
            "reliability": ("icc_c from the caller's split halves" if halves[block] is not None
                            else "not computed (halves=None): reliability_icc_c is NaN"),
            "top_k_options": list(res.top_k_options),
            "chosen": _chosen(res),
            "chosen_counts": _chosen_counts(res),
            "schedule_hash": res.schedule_hash,
            "runtime_s": round(time.perf_counter() - t0, 2),
            "component": None,
        }

    manifest = _manifest(run_id=run_id, roi_set_label=roi_set_label, label=label, settings=settings,
                         block_names=block_names, motion=motion, per_block=per_block, summary=summary,
                         plans=plans, subject_table=subject_table, covariates_table=covariates_table,
                         definitions=definitions)
    path = write_results(results_root, run_id, manifest, tables)
    return read_results(path)


def cv_dataset(
    ds: AnalysisDataset,
    block: str,
    *,
    settings: CVRegressionSettings,
    label: str = "cohort",
    subject_table,
    covariates_table=None,
) -> CVRegressionData:
    """The subject-table join and the in-sample runner's Option B listwise drop, for several outcomes.

    A person is dropped when it is not in the table, misses ANY outcome, or misses a
    covariate (first reason wins, in the in-sample runner's order);
    ``dropped["missing_outcome_by_column"]`` names which outcome each missing-outcome person lacks.
    """
    meta = ds.sample_meta
    outcomes = tuple(settings.outcomes)
    Y, y_in = align_table(subject_table, meta, outcomes,
                          folder_labels=folder_labels(subject_table, label), role="outcome")
    C = c_in = None
    if settings.covariates:
        C, c_in = align_table(covariates_table, meta, settings.covariates,
                              folder_labels=folder_labels(covariates_table, label), role="covariate")
    ids = meta["subject_id"].astype(str).tolist()
    y_any = np.where(np.isfinite(Y).all(axis=1), 0.0, np.nan)      # drop on "any outcome missing"
    keep, dropped = listwise(ids, y_any, y_in, settings.covariates, C, c_in)
    missing = set(dropped["missing_outcome"])
    dropped["missing_outcome_by_column"] = {
        col: [i for i, ok in zip(ids, np.isfinite(Y[:, j])) if i in missing and not ok]
        for j, col in enumerate(outcomes)}
    if not keep.any():
        raise ValueError(f"block {block!r}: no subject is left after the listwise drop on {list(outcomes)} + "
                         f"covariates {list(settings.covariates)}")
    idx = np.flatnonzero(keep)
    ds = replace(subset_dataset(ds, idx), confounds=None if C is None else C[idx])
    Yk = Y[idx]
    stats = {col: outcome_stats(Yk[:, j], col, block) for j, col in enumerate(outcomes)}
    return CVRegressionData(block=block, dataset=ds, Y=Yk, reliability=reliability(ds), dropped=dropped,
                            outcome_stats=stats)


# --- tables + manifest -----------------------------------------------------------------------------

def _tables(d: CVRegressionData, res: CVRidgeResult) -> CVRegressionBlockResults:
    fm = d.dataset.feature_meta
    rel = d.reliability.reindex(fm.index).to_numpy(dtype=float)
    ids = np.array(d.subject_ids, dtype=object)
    feats = pd.concat([pd.DataFrame({
        "feature_id": [str(f) for f in fm.index], "outcome": o,
        "roi_source": fm["roi_source"].to_numpy(), "roi_target": fm["roi_target"].to_numpy(),
        "is_diagonal": fm["is_diagonal"].to_numpy(dtype=bool),
        "mean_weight": res.mean_weight[j], "haufe_pattern": res.haufe_pattern[j],
        "selection_frequency": res.selection_frequency[j], "reliability_icc_c": rel,
    }) for j, o in enumerate(res.outcomes)], ignore_index=True)[list(CVREGRESSION_FEATURE_COLUMNS)]
    pred = res.predictions.assign(subject_id=ids[res.predictions["row"].to_numpy()])  # row → subject id
    pred = pred[list(CVREGRESSION_PREDICTION_COLUMNS)]
    return CVRegressionBlockResults(cv_metrics=res.metrics, cv_summary=res.summary, cv_folds=res.folds,
                                    permnull=res.null, features=feats, predictions=pred)


def _chosen(res: CVRidgeResult) -> dict:
    """``{outcome: {alpha: [[per fold] per repeat], top_k: [[...]]}}`` (top_k null = every feature)."""
    out = {}
    for o in res.outcomes:
        f = res.folds[res.folds["outcome"] == o]
        reps = [f[f["repeat"] == r] for r in range(res.config.n_repeats)]
        out[o] = {"alpha": [g["chosen_alpha"].tolist() for g in reps],
                  "top_k": [[None if np.isnan(k) else int(k) for k in g["chosen_top_k"]] for g in reps]}
    return out


def _chosen_counts(res: CVRidgeResult) -> dict:
    out = {}
    for o in res.outcomes:
        f = res.folds[res.folds["outcome"] == o]
        top_k = ["all" if np.isnan(k) else str(int(k)) for k in f["chosen_top_k"]]
        out[o] = {"alpha": {f"{a:.4g}": c for a, c in sorted(Counter(f["chosen_alpha"]).items())},
                  "top_k": dict(sorted(Counter(top_k).items()))}
    return out


def _manifest(*, run_id, roi_set_label, label, settings, block_names, motion, per_block, summary, plans,
              subject_table, covariates_table, definitions) -> dict:
    stats = [per_block[b]["outcome"] for b in block_names]
    shared = stats[0] if all(s == stats[0] for s in stats) else None
    any_plan = plans[block_names[0]]
    multi = len(settings.outcomes) > 1
    return jsonable({
        "analysis": ANALYSIS,
        "created": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "roi_set_label": roi_set_label,
        "design": "single",
        "label": label,
        "folder_labels": [label],
        "blocks": list(block_names),
        **run_echo(None, motion),
        "outcomes": {"columns": list(settings.outcomes), "subject_table": table_name(subject_table),
                     "stats": shared,
                     "stats_note": None if shared is not None
                     else "the analysed rows differ by block — see per_block.<block>.outcome"},
        "family": list(settings.outcomes) if multi else None,
        "family_note": ("one person permutation moves every outcome; p_perm_family = (1 + #{max over "
                        "outcomes of the null >= observed}) / (n_perm + 1), per block" if multi
                        else "one outcome: p_perm_family equals p_perm"),
        "model": MODEL,
        "alpha_grid": list(settings.alpha_grid),
        "screening": settings.screening,
        "top_k_grid": list(settings.top_k_grid) if settings.screening else None,
        "screening_reliability_criterion": (settings.reliability_criterion
                                            if settings.screening == "reliability" else None),
        "cv": {"n_splits_outer": settings.n_splits, "n_repeats": settings.n_repeats,
               "n_splits_inner": settings.n_splits_inner, "grouping": "subject",
               "splitter": "shuffled grouped K-fold (core.cvregress.grouped_kfold)",
               "inner_selection": "pooled inner squared error; ties: smaller top_k, then larger alpha"},
        "seed": settings.seed,
        "seeds": {"seed": settings.seed, "fold_seeds": list(any_plan.plan.fold_seeds),
                  "fold_seeds_note": "numpy.random.SeedSequence(seed).generate_state(n_repeats); repeat r's "
                                     "outer and inner splits are drawn from default_rng(fold_seeds[r])",
                  "permutation_seed": settings.seed,
                  "permutation_note": "core.regression.draw_schedule(n, n_permutations, seed)"},
        "statistic": "mean over repeats of the pooled out-of-fold R^2, per outcome",
        "metrics_note": R2_NOTE,
        "permutation": PERMUTATION,
        "permutation_null": any_plan.null_scheme,
        "n_permutations": settings.n_permutations,
        "schedule": {"seed": settings.seed, "n_permutations": settings.n_permutations,
                     "n_distinct_subject_lists": len({tuple(per_block[b]["retained"]) for b in block_names})},
        "summary": summary,
        "covariates": list(settings.covariates),
        "confound_adjustment": CONFOUND_ADJUSTMENT if settings.covariates else None,
        "adjust_outcome": settings.adjust_outcome,
        "outcome_adjustment": CONFOUND_ADJUSTMENT if settings.adjust_outcome else None,
        "interpretation_note": INTERPRETATION_NOTE,
        "reliability_reported": "icc_c (features_.reliability_icc_c; NaN without halves)",
        "fc_ec_comparison": False,
        "subject_table": table_name(subject_table),
        "covariates_table": table_name(covariates_table),
        "per_block": per_block,
        "derived_features": True,
        "definitions": dict(definitions),
        "qc_inclusion": DERIVED_QC_NOTE,
        "exclusion_report": None,
        "ec_symmetry": None,
        "source_bundles": None,
        "settings_echo": asdict(settings),
    })


def _check_settings(settings, label, subject_table, covariates_table) -> None:
    if not isinstance(settings, CVRegressionSettings):
        raise TypeError(f"settings must be a CVRegressionSettings, got {type(settings).__name__}")
    outcomes = settings.outcomes
    if isinstance(outcomes, str) or not outcomes or not all(isinstance(o, str) and o for o in outcomes):
        raise ValueError("settings.outcomes must be a non-empty tuple of outcome column names, "
                         f"got {outcomes!r}")
    if len(set(outcomes)) != len(outcomes):
        raise ValueError(f"settings.outcomes has duplicates: {outcomes}")
    both = [o for o in outcomes if o in settings.covariates]
    if both:
        raise ValueError(f"outcome(s) {both} are also covariates")
    if len(set(settings.covariates)) != len(settings.covariates):
        raise ValueError(f"settings.covariates has duplicates: {settings.covariates}")
    if settings.adjust_outcome and not settings.covariates:
        raise ValueError("adjust_outcome=True needs settings.covariates to adjust the outcome for")
    if int(settings.n_permutations) < 1:
        raise ValueError("n_permutations must be >= 1 (the runner always reports permutation p values)")
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string")
    if subject_table is None:
        raise ValueError("run_cv_regression_features needs a subject_table holding the outcome column(s)")
    check_covariate_args(settings.covariates, covariates_table)
