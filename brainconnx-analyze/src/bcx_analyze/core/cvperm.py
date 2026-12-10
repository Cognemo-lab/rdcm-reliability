"""The CV driver + CV-level permutation test (D10, D11) — the classification core.

The explicit loop the analysis seam (§2.2) argues for: rather than sklearn's
``cross_validate``, a small driver that (a) slices side data to each fold via
:func:`~bcx_analyze.core.infold.slice_context`, (b) rebuilds a *fresh* pipeline per
fold so nothing carries across, and (c) can re-run the **entire** CV — filter refit
inside every fold included — on permuted labels (D11). That last property is why
the permutation lives here and not in :mod:`bcx_analyze.core.permutation` (which is
the mass-univariate t-map null): here the statistic is the cross-validated
classifier performance, and the whole in-fold reduction must be re-run under the
null or the permutation p-value is optimistic.

- :func:`run_cv` — one cross-validation: per-fold metrics, pooled out-of-fold
  metrics, per-feature selection frequency across folds, and the fold-averaged
  model coefficients.
- :func:`permute_labels_within_groups` — the null-preserving relabelling, matched
  to the design (paired sign-flip / unpaired subject-level shuffle).
- :func:`cv_permutation_test` — observed :func:`run_cv` plus ``n_permutations``
  re-runs of the whole CV on permuted labels; returns the pooled-statistic null
  (both ``bac`` and ``auc``) and the empirical p-value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bcx_analyze.core.cv import make_splitter
from bcx_analyze.core.infold import slice_context
from bcx_analyze.core.massuniv import detect_design
from bcx_analyze.core.metrics import classification_metrics
from bcx_analyze.core.permutation import add_one_p

FOLD_COLUMNS = (
    "fold_id", "n_train", "n_test", "n_selected",
    "acc", "sensitivity", "specificity", "bac", "auc",
)


@dataclass
class CVResult:
    """One cross-validation run."""

    fold_table: pd.DataFrame          # one row per fold, columns = FOLD_COLUMNS
    pooled: dict                       # pooled out-of-fold metrics (D18)
    selection_frequency: np.ndarray    # [n_features] fraction of folds a feature survived
    mean_coef: np.ndarray              # [n_features] fold-mean coef where selected, else NaN
    oof: pd.DataFrame                  # pooled out-of-fold predictions (row, y_true, y_pred, score)
    design: str
    n_features: int


@dataclass
class CVPermutationResult:
    """A CV-level permutation test (D11)."""

    observed: CVResult
    null_bac: np.ndarray              # [n_permutations] pooled BAC per permutation
    null_auc: np.ndarray              # [n_permutations] pooled AUC per permutation
    p_perm: float                     # empirical p for `statistic`
    statistic: str
    n_permutations: int
    seed: int


def run_cv(
    dataset,
    build_pipeline,
    *,
    n_splits: int = 5,
    is_permutation: bool = False,
    y_override: np.ndarray | None = None,
    splitter=None,
) -> CVResult:
    """Cross-validate ``build_pipeline()`` over ``dataset`` (D10).

    ``build_pipeline`` is a zero-arg callable returning a fresh
    :class:`~bcx_analyze.core.infold.InFoldPipeline`, rebuilt per fold. ``y_override``
    substitutes labels (the permutation path) without touching the dataset; the
    splitter is re-derived from the labels in force, so a permuted paired design
    stays paired.

    ``splitter`` (default ``None``) overrides the design-derived splitter with any
    sklearn-style grouped splitter (``split(X, y, groups)``). The nested-CV driver
    uses it to run the *inner* loop under ``GroupKFold`` in both designs — a
    paired design would otherwise derive leave-one-subject-out inside every
    outer fold, which is prohibitively slow (D27). ``design`` is still detected
    from the labels in force. With ``None`` the behaviour is exactly as before.
    """
    X = dataset.X
    y = dataset.y if y_override is None else np.asarray(y_override)
    groups = dataset.groups
    p = X.shape[1]

    if splitter is None:
        splitter, design = make_splitter(groups, y, n_splits=n_splits)
    else:
        design = detect_design(groups, y)

    fold_rows: list[dict] = []
    oof_rows, oof_true, oof_pred, oof_score = [], [], [], []
    selected_count = np.zeros(p, dtype=np.int64)   # folds each feature survived the filter
    coef_sum = np.zeros(p, dtype=float)            # Σ coef over folds where selected
    coef_count = np.zeros(p, dtype=np.int64)       # #folds each feature was selected

    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups)):
        ctx_train = slice_context(dataset, train_idx, fold_id, is_permutation)
        ctx_test = slice_context(dataset, test_idx, fold_id, is_permutation)

        pipe = build_pipeline()
        pipe.fit(X[train_idx], y[train_idx], ctx_train)
        y_pred = pipe.predict(X[test_idx], ctx_test)
        score = pipe.decision_scores(X[test_idx], ctx_test)

        sel = pipe.selected_indices(p)             # original indices used this fold
        selected_count[sel] += 1
        _accumulate_coef(pipe, sel, coef_sum, coef_count)

        metrics = classification_metrics(y[test_idx], y_pred, score)
        fold_rows.append({
            "fold_id": fold_id,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "n_selected": int(sel.size),
            **metrics,
        })
        oof_rows.extend(test_idx.tolist())
        oof_true.extend(y[test_idx].tolist())
        oof_pred.extend(np.asarray(y_pred).tolist())
        oof_score.extend(np.asarray(score, dtype=float).tolist())

    if not fold_rows:
        raise ValueError("cross-validation produced no folds; check n_splits vs group count")

    fold_table = pd.DataFrame(fold_rows, columns=list(FOLD_COLUMNS))
    pooled = classification_metrics(
        np.asarray(oof_true), np.asarray(oof_pred), np.asarray(oof_score, dtype=float)
    )
    n_folds = len(fold_rows)
    selection_frequency = selected_count / n_folds
    with np.errstate(invalid="ignore"):
        mean_coef = np.where(coef_count > 0, coef_sum / np.maximum(coef_count, 1), np.nan)

    oof = pd.DataFrame({
        "row": oof_rows, "y_true": oof_true, "y_pred": oof_pred, "score": oof_score,
    })
    return CVResult(
        fold_table=fold_table,
        pooled=pooled,
        selection_frequency=selection_frequency,
        mean_coef=mean_coef,
        oof=oof,
        design=design,
        n_features=p,
    )


def _accumulate_coef(pipe, sel: np.ndarray, coef_sum, coef_count) -> None:
    """Fold-map the estimator's per-feature coefficients back onto original indices.

    ``sel`` are the original feature indices surviving reduction, in the order the
    estimator sees them, so ``coef_[j]`` belongs to feature ``sel[j]``. Estimators
    without ``coef_`` contribute nothing (``mean_coef`` stays NaN).
    """
    est = pipe.estimator
    coef = getattr(est, "coef_", None)
    if coef is None:
        return
    coef = np.ravel(coef)
    if coef.size != sel.size:
        # Defensive: a reduction step's mask disagreed with the estimator width.
        return
    coef_sum[sel] += coef
    coef_count[sel] += 1


# --- permutation-preserving relabelling --------------------------------------

def permute_labels_within_groups(y, groups, rng) -> np.ndarray:
    """Relabel ``y`` in a way the null hypothesis makes exchangeable, respecting groups.

    - **paired** — for each subject, randomly swap or keep its two condition labels
      (the sign-flip equivalent); every subject still carries exactly one 0 and one
      1, so the design stays paired and folds stay balanced.
    - **unpaired, one row per subject** — permute labels across subjects.
    - **unpaired, multiple rows per subject** — permute at the *subject* level, so a
      subject keeps a single (permuted) label across its rows and grouping is never
      broken.

    Deterministic given ``rng`` (a ``numpy.random.Generator``).
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    design = detect_design(groups, y)

    if design == "paired":
        out = y.copy()
        for g in np.unique(groups):
            gi = np.where(groups == g)[0]          # exactly two rows, one per class
            if rng.integers(0, 2):
                out[gi] = out[gi][::-1]             # swap the subject's two labels
        return out

    unique_groups, counts = np.unique(groups, return_counts=True)
    if (counts == 1).all():
        return y[rng.permutation(y.size)]

    # multi-row unpaired: one label per subject, permuted at the subject level.
    group_label = {g: y[groups == g][0] for g in unique_groups}
    labels = np.array([group_label[g] for g in unique_groups])
    permuted = labels[rng.permutation(labels.size)]
    mapping = dict(zip(unique_groups, permuted))
    return np.array([mapping[g] for g in groups])


def cv_permutation_test(
    dataset,
    build_pipeline,
    *,
    n_permutations: int,
    seed: int,
    statistic: str = "bac",
    n_splits: int = 5,
) -> CVPermutationResult:
    """Observed :func:`run_cv` + ``n_permutations`` whole-CV re-runs on permuted labels (D11).

    Each permutation re-runs the *entire* CV — the in-fold reliability filter refit
    inside every fold every time — so the null reflects the full modelling pipeline,
    not a frozen feature set. The pooled ``bac`` and ``auc`` are both recorded per
    permutation; ``p_perm`` is the add-one empirical p for ``statistic``.

    Single-process, but the permutation schedule is drawn up front and consumed by a
    single ``_run_one`` closure, so the loop is a drop-in ``map`` for a future
    parallel backend.
    """
    if statistic not in ("bac", "auc"):
        raise ValueError(f"statistic must be 'bac' or 'auc', got {statistic!r}")

    observed = run_cv(dataset, build_pipeline, n_splits=n_splits)
    obs_stat = observed.pooled[statistic]

    rng = np.random.default_rng(seed)
    # Draw the whole relabelling schedule from the seeded generator first, so the
    # permutation loop is order-independent and parallelisable without changing the
    # result.
    schedule = [
        permute_labels_within_groups(dataset.y, dataset.groups, rng)
        for _ in range(n_permutations)
    ]

    def _run_one(y_perm):
        return run_cv(
            dataset, build_pipeline, n_splits=n_splits,
            is_permutation=True, y_override=y_perm,
        ).pooled

    null_bac = np.empty(n_permutations, dtype=float)
    null_auc = np.empty(n_permutations, dtype=float)
    for i, y_perm in enumerate(schedule):
        pooled = _run_one(y_perm)
        null_bac[i] = pooled["bac"]
        null_auc[i] = pooled["auc"]

    null_stat = null_bac if statistic == "bac" else null_auc
    p_perm = empirical_p(null_stat, obs_stat)

    return CVPermutationResult(
        observed=observed,
        null_bac=null_bac,
        null_auc=null_auc,
        p_perm=p_perm,
        statistic=statistic,
        n_permutations=n_permutations,
        seed=seed,
    )


def empirical_p(null: np.ndarray, observed: float) -> float:
    """Add-one empirical p: ``(1 + #{null >= observed}) / (n + 1)`` (never 0).

    NaN entries in the null (a degenerate permuted fold) do not count toward the
    exceedance, matching "how often does chance beat the observed".
    """
    null = np.asarray(null, dtype=float)
    ge = int(np.sum(null >= observed))       # NaN comparisons are False
    return add_one_p(ge, null.size)
