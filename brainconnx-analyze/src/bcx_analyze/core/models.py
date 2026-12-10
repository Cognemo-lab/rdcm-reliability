"""Model registry — stock sklearn estimators behind one name lookup.

The classification driver stays estimator-agnostic; the adapter names a model and
:func:`make_model` returns a fresh, unfitted sklearn estimator (``fit`` / ``predict``
/ ``decision_function`` or ``predict_proba``). Two models ship: the primary
(``logreg``) plus one linear alternative (``svm_linear``); further models (RF,
LDA, PLS-DA) are not built yet.

Both estimators expose ``coef_`` after fitting, which the CV driver averages across
folds for the per-feature ``mean_coef`` back-projection. A fixed ``random_state``
keeps any internal solver randomness deterministic, so a permutation null is exactly
reproducible from its seed.

The only tunable exposed is the inverse regularisation strength ``C`` (D27): both
estimators are L2-penalised linear models, so ``C`` is the one knob the tuning
slice sweeps alongside the reliability filter's ``top_k``. Anything else is
rejected rather than silently ignored.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


class ModelError(Exception):
    """An unknown model name, an invalid ``C``, or an unsupported keyword was requested."""


def make_model(name: str, *, C: float = 1.0, **unknown):
    """Return a fresh unfitted estimator for ``name`` (``"logreg"`` | ``"svm_linear"``).

    ``C`` is the inverse L2 regularisation strength shared by both estimators
    (default 1.0, the original placeholder setting). It must be a finite positive number.
    Any other keyword raises :class:`ModelError` so a misspelt hyperparameter can
    never be dropped on the floor.
    """
    if unknown:
        raise ModelError(
            f"make_model({name!r}) got unsupported keyword(s) {sorted(unknown)}; "
            "only C is tunable"
        )
    C = _check_C(C)
    if name == "logreg":
        # liblinear: robust for small n / large P binary problems; L2 penalty.
        # max_iter well above the default so it converges on P ~ 2000.
        return LogisticRegression(
            solver="liblinear", C=C, max_iter=5000, random_state=0
        )
    if name == "svm_linear":
        return LinearSVC(C=C, max_iter=20000, random_state=0)
    raise ModelError(
        f"unknown model {name!r}; available: 'logreg' (primary), 'svm_linear'"
    )


def _check_C(C) -> float:
    if isinstance(C, bool) or not isinstance(C, (int, float, np.integer, np.floating)):
        raise ModelError(f"C must be a positive number, got {C!r}")
    C = float(C)
    if not np.isfinite(C) or C <= 0:
        raise ModelError(f"C must be finite and > 0, got {C!r}")
    return C
