"""Cross-validation splitter selection — one code path, grouping mandatory (D10).

The classification driver never picks a splitter by hand; it is *derived* from the
(``groups``, ``y``) structure the same way the mass-univariate design is detected
(:func:`bcx_analyze.core.massuniv.detect_design`), so there is no switch to
misconfigure and a paired design can never accidentally leak a subject across the
train/test boundary:

- **paired** — every subject contributes exactly one sample per class →
  :class:`~sklearn.model_selection.LeaveOneGroupOut`. Each held-out subject
  supplies one row of each class, so folds are automatically class-balanced (D10).
- **unpaired, one row per subject** — use
  :class:`~sklearn.model_selection.StratifiedGroupKFold` when both classes have at
  least ``n_splits`` groups, so class proportions are preserved across folds.
- **unpaired otherwise** (multiple rows per subject, or too few groups per class to
  stratify) — plain :class:`~sklearn.model_selection.GroupKFold`; grouping is what
  matters, stratification is a bonus we take only when it is well-defined.

Grouping is always by subject id, so with one row per subject the grouped
splitter is mathematically identical to ordinary k-fold / LOO — the unique-subject
case falls out as the degenerate case (D10). Fold indices come from the returned
splitter's ``split(X, y, groups)``.

:func:`check_class_subjects` is the runners' per-block check of the class sizes
(R122): a class carried by fewer than 2 subjects is refused (a training fold would
hold no row of it), and an unpaired class carried by fewer than ``n_splits``
subjects is warned about (:class:`ClassBalanceWarning`): some test folds then hold
one class only, so their sensitivity or specificity and AUC are NaN and their
``bac`` is the recall of the one class present. The pooled (out-of-fold) metrics
are unaffected; the per-fold ``bac`` and its fold mean are not balanced accuracies.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.model_selection import (
    GroupKFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
)

from bcx_analyze.core.massuniv import detect_design


def make_splitter(groups: np.ndarray, y: np.ndarray, *, n_splits: int = 5):
    """Return ``(splitter, design)`` for the (groups, y) structure (D10).

    ``design`` is ``"paired"`` or ``"unpaired"``. The splitter obeys the sklearn
    splitter API (``split(X, y, groups) -> (train_idx, test_idx)``); the caller
    drives the loop.
    """
    design = detect_design(groups, y)
    if design == "paired":
        return LeaveOneGroupOut(), design

    groups = np.asarray(groups)
    y = np.asarray(y)
    _, counts = np.unique(groups, return_counts=True)
    one_row_per_group = bool((counts == 1).all())
    if one_row_per_group and _groups_per_class_at_least(groups, y, n_splits):
        return StratifiedGroupKFold(n_splits=n_splits), design
    return GroupKFold(n_splits=n_splits), design


def _groups_per_class_at_least(groups: np.ndarray, y: np.ndarray, n_splits: int) -> bool:
    """True iff every class is carried by ``>= n_splits`` distinct groups.

    Only meaningful when each group is a single row (one label); that is the
    caller's guard. Stratified grouped CV needs at least ``n_splits`` groups in
    each class or it cannot place a group of each class in every fold.
    """
    unique_groups = np.unique(groups)
    group_label = {g: y[groups == g][0] for g in unique_groups}
    for c in np.unique(y):
        if sum(1 for g in unique_groups if group_label[g] == c) < n_splits:
            return False
    return True


class ClassBalanceWarning(UserWarning):
    """A class has fewer subjects than ``n_splits``: some test folds hold one class only (R122)."""


def check_class_subjects(groups, y, *, n_splits: int, labels=None, what: str = "") -> dict:
    """Refuse a class under 2 subjects; warn when an unpaired class has fewer than ``n_splits`` (R122).

    ``labels`` (optional) maps a class value to its name for the messages (e.g. the
    folder labels by ``y``); ``what`` prefixes them (e.g. the block). Returns the
    number of distinct subjects per class, ``{class: count}``. Raises ``ValueError``.
    """
    groups = np.asarray(groups)
    y = np.asarray(y)
    counts = {c.item() if hasattr(c, "item") else c: int(np.unique(groups[y == c]).size)
              for c in np.unique(y)}
    names = {c: (f"{labels[c]!r} (y={c})" if labels is not None else f"y={c}") for c in counts}
    shown = ", ".join(f"{names[c]}: {n}" for c, n in counts.items())
    prefix = f"{what}: " if what else ""
    if len(counts) < 2:
        raise ValueError(f"{prefix}classification needs two classes; the labels hold one ({shown} subjects)")
    small = [c for c, n in counts.items() if n < 2]
    if small:
        raise ValueError(
            f"{prefix}every class needs at least 2 subjects (a training fold would otherwise hold no row "
            f"of it); subjects per class: {shown}"
        )
    if detect_design(groups, y) == "unpaired":
        few = [c for c, n in counts.items() if n < n_splits]
        if few:
            warnings.warn(
                f"{prefix}{', '.join(names[c] for c in few)} has fewer subjects than n_splits={n_splits} "
                f"(subjects per class: {shown}): GroupKFold is used and some test folds hold one class "
                "only, so their sensitivity or specificity and AUC are NaN and their bac is the recall of "
                "the one class present; the pooled metrics are unaffected, the per-fold bac and its fold "
                "mean are not balanced accuracies",
                ClassBalanceWarning, stacklevel=2,
            )
    return counts
