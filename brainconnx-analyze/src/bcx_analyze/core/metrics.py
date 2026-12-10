"""Classification metrics (D18) — computed from sklearn's metric functions.

One dict per prediction set (a fold, or the pooled out-of-fold predictions):
accuracy, sensitivity, specificity, balanced accuracy, and AUC. The two-group
convention is fixed: **class 1 is positive**, class 0 negative, so sensitivity is
recall on class 1 and specificity recall on class 0.

AUC needs both classes present and a continuous ``score`` for the positive class
(``predict_proba[:, 1]`` or ``decision_function``); a fold with only one true
class yields ``NaN`` AUC rather than a crash (paired LOO folds always carry both,
but a permuted or unpaired fold need not).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

_LABELS = (0, 1)


def classification_metrics(y_true, y_pred, score) -> dict:
    """``{acc, sensitivity, specificity, bac, auc}`` for one set of predictions (D18)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=_LABELS).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan   # recall, class 1
    specificity = tn / (tn + fp) if (tn + fp) else np.nan   # recall, class 0

    if np.unique(y_true).size < 2:
        auc = np.nan
    else:
        auc = float(roc_auc_score(y_true, score))

    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "bac": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": auc,
    }
