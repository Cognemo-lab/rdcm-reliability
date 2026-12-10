"""Classification metrics (D18) — hand-computed cases and single-class handling."""

from __future__ import annotations

import numpy as np
import pytest

from bcx_analyze.core.metrics import classification_metrics


def test_hand_computed_confusion_matrix():
    #             idx:   0    1    2    3    4
    y_true = np.array([  0,   0,   1,   1,   1])
    y_pred = np.array([  0,   1,   1,   1,   0])
    score  = np.array([0.1, 0.4, 0.9, 0.8, 0.3])
    # TN=1 (0->0), FP=1 (0->1), TP=2 (1->1 twice), FN=1 (1->0)
    m = classification_metrics(y_true, y_pred, score)
    assert m["acc"] == pytest.approx(3 / 5)
    assert m["sensitivity"] == pytest.approx(2 / 3)     # TP/(TP+FN)
    assert m["specificity"] == pytest.approx(1 / 2)     # TN/(TN+FP)
    assert m["bac"] == pytest.approx(np.mean([2 / 3, 1 / 2]))
    # AUC = P(pos score > neg score): 5 of 6 concordant pairs
    assert m["auc"] == pytest.approx(5 / 6)


def test_single_class_fold_auc_nan_no_crash():
    y_true = np.array([1, 1, 1])
    y_pred = np.array([1, 1, 0])
    score = np.array([0.9, 0.8, 0.2])
    m = classification_metrics(y_true, y_pred, score)
    assert np.isnan(m["auc"])               # AUC undefined with one class present
    assert np.isnan(m["specificity"])       # no true negatives possible
    assert m["sensitivity"] == 2 / 3
    assert np.isfinite(m["acc"]) and np.isfinite(m["bac"])
