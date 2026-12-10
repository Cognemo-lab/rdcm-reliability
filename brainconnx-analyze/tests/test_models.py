"""Model registry — the two built estimators; the rest are not built yet."""

from __future__ import annotations

import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from bcx_analyze.core.models import ModelError, make_model


def test_logreg_is_primary():
    m = make_model("logreg")
    assert isinstance(m, LogisticRegression)
    assert m.C == 1.0 and m.max_iter >= 1000


def test_svm_linear_available():
    assert isinstance(make_model("svm_linear"), LinearSVC)


def test_unknown_model_raises():
    with pytest.raises(ModelError, match="unknown model"):
        make_model("random_forest")


# --- C (D27) ------------------------------------------------------------------

@pytest.mark.parametrize("name", ["logreg", "svm_linear"])
def test_C_is_honoured_on_both_estimators(name):
    assert make_model(name, C=0.05).C == 0.05
    assert make_model(name, C=10).C == 10.0
    assert make_model(name).C == 1.0                     # default unchanged


@pytest.mark.parametrize("name", ["logreg", "svm_linear"])
@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "1.0", None, True])
def test_non_positive_or_non_numeric_C_raises(name, bad):
    with pytest.raises(ModelError, match="C must be"):
        make_model(name, C=bad)


def test_unknown_kwargs_raise():
    with pytest.raises(ModelError, match="unsupported keyword"):
        make_model("logreg", penalty="l1")
    with pytest.raises(ModelError, match="unsupported keyword"):
        make_model("svm_linear", c=1.0)                  # a misspelt C must not be dropped
