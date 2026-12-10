"""Confound residualisation — label-blind OLS adjustment of features on covariates (D6).

Every feature column is regressed on the design ``[1, C]`` (intercept always
included) and replaced by its residual. The residualiser **never sees ``y``**:
fitting the adjustment with the outcome in the model is the classic leak
(design note D6, caveat b), so neither function here accepts it.

Two entry points, matching the two places §4 says a data-driven step runs:

- :func:`residualize` — the **pre-test** path for mass-univariate analysis. There
  is no CV, so the betas are fitted once on the full sample and applied to it
  (``fit_on=None``). ``fit_on`` exists for callers who want to fit on a subset
  and apply everywhere (the in-fold semantics below, exposed functionally).
- :class:`ConfoundResidualizer` — the **in-fold** :class:`~bcx_analyze.core.infold.InFoldStep`
  for ML. ``fit`` learns the betas from the **train** slice's ``ctx.confounds``;
  ``transform`` subtracts ``[1, ctx.confounds] @ coef_`` using the confounds of
  whichever slice is being passed (train at fit time, test at predict time). The
  driver's :func:`~bcx_analyze.core.infold.slice_context` guarantees those are
  already the matching rows.

Aux channels (the split halves ``half1`` / ``half2``) are **not** residualised:
:class:`~bcx_analyze.core.infold.ReliabilityFilter` reads only ``aux``, so the
pipeline order between the two steps does not matter for correctness — but the
residualiser goes **first** so the scaler and estimator see adjusted features.

Both runners expose the adjustment as opt-in: there is no automatic
adjusted-vs-unadjusted double run. Run twice (with and without covariates) and
let the manifest's ``"covariates"`` list tell the two artifacts apart.
"""

from __future__ import annotations

import numpy as np

from bcx_analyze.core.infold import FoldContext, InFoldError


def _as_confound_matrix(C, n_rows: int, *, what: str = "C") -> np.ndarray:
    """Coerce ``C`` to a finite float ``[n_rows, k]`` matrix (``k`` may be 0)."""
    C = np.asarray(C, dtype=float)
    if C.ndim == 1:
        C = C[:, None]
    if C.ndim != 2:
        raise ValueError(f"{what} must be 2D [n_samples, n_confounds], got shape {C.shape}")
    if C.shape[0] != n_rows:
        raise ValueError(f"{what} has {C.shape[0]} rows but X has {n_rows}")
    if C.size and not np.isfinite(C).all():
        bad = np.argwhere(~np.isfinite(C))
        rows = sorted(set(bad[:, 0].tolist()))
        cols = sorted(set(bad[:, 1].tolist()))
        raise ValueError(
            f"{what} contains non-finite values (rows {rows[:10]}, columns {cols}); "
            "covariates must be complete — impute or drop upstream"
        )
    return C


def _check_X(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D [n_samples, n_features], got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError(
            "X contains non-finite values; OLS residualisation would propagate NaN "
            "through every affected column"
        )
    return X


def _design(C: np.ndarray) -> np.ndarray:
    """``[1, C]`` — the intercept is always part of the design."""
    return np.column_stack([np.ones(C.shape[0]), C])


def _check_fit_rows(n_rows: int, n_confounds: int, *, error: type[Exception] = ValueError) -> None:
    """Refuse a fit whose rows do not exceed ``k + 1`` (k covariates plus the intercept, R109).

    With ``n_rows <= k + 1`` the OLS fit is exact: every fitted feature is wiped to a
    zero residual, which no later step can tell from a real result.
    """
    if n_rows <= n_confounds + 1:
        raise error(
            f"the covariate fit uses {n_rows} row(s) for {n_confounds} covariate(s) plus the "
            f"intercept; it needs more than {n_confounds + 1} rows (otherwise the fit is exact and "
            "every fitted feature becomes a zero residual) — use fewer covariates or more subjects"
        )


def _fit_betas(D: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS betas ``[k+1, n_features]`` of every column of X on the design D."""
    beta, *_ = np.linalg.lstsq(D, X, rcond=None)
    return beta


def residualize(X, C, *, fit_on=None) -> np.ndarray:
    """OLS-residualise every column of ``X`` on the design ``[1, C]``.

    Parameters
    ----------
    X : ``[n_samples, n_features]`` finite float matrix.
    C : ``[n_samples, n_confounds]`` finite float matrix (a 1D vector is treated
        as one confound). **Zero columns → ``X`` is returned unchanged**: with only
        the intercept in the design the "adjustment" would merely demean each
        feature, which is not what asking for no covariates means.
    fit_on : optional row indices. When given, the betas are fitted on those rows
        only and applied to **all** rows (the in-fold semantics). The default
        fits on every row — the label-blind pre-test path for mass-univariate.

    The intercept is always included, so residuals are mean-zero over the fitting
    rows. ``y`` is never an input. The fitting rows must exceed ``k + 1`` (k
    covariates plus the intercept), else a ValueError: an exact fit would wipe
    every feature to zero.
    """
    X = _check_X(X)
    C = _as_confound_matrix(C, X.shape[0])
    if C.shape[1] == 0:
        return X
    D = _design(C)
    if fit_on is None:
        _check_fit_rows(X.shape[0], C.shape[1])
        beta = _fit_betas(D, X)
    else:
        idx = np.asarray(fit_on)
        if idx.size == 0:
            raise ValueError("fit_on selects no rows")
        _check_fit_rows(D[idx].shape[0], C.shape[1])
        beta = _fit_betas(D[idx], X[idx])
    return X - D @ beta


class ConfoundResidualizer:
    """In-fold, label-blind OLS residualisation on ``ctx.confounds`` (D6, §2.3).

    ``fit(X, y=None, *, ctx)`` regresses every column of the **train** ``X`` on
    ``[1, ctx.confounds]`` (the train slice, pre-sliced by the driver) and stores
    ``coef_`` of shape ``[n_confounds + 1, n_features]``. ``y`` is accepted only
    to satisfy the :class:`~bcx_analyze.core.infold.InFoldStep` signature and is
    never read. ``transform(X, *, ctx)`` subtracts ``[1, ctx.confounds] @ coef_``
    using the confounds of the slice being passed — train at fit time, test at
    predict time — so a test row is adjusted with betas it never influenced.

    ``fit`` refuses (:class:`~bcx_analyze.core.infold.InFoldError`) a train slice whose
    rows do not exceed ``n_confounds + 1``: the fit would be exact.

    Has no ``mask_``: it changes values, not the feature set, so
    :meth:`~bcx_analyze.core.infold.InFoldPipeline.selected_indices` passes every
    index straight through.
    """

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None
        self.n_confounds_: int | None = None

    @staticmethod
    def _confounds(ctx: FoldContext, n_rows: int) -> np.ndarray:
        if ctx.confounds is None:
            raise InFoldError(
                "ConfoundResidualizer needs ctx.confounds but the dataset carries none; "
                "the adapter did not attach covariates (see "
                "bcx_analyze.connectivity.covariates.attach_covariates)"
            )
        return _as_confound_matrix(ctx.confounds, n_rows, what="ctx.confounds")

    def fit(self, X, y=None, *, ctx: FoldContext) -> "ConfoundResidualizer":
        X = _check_X(X)
        C = self._confounds(ctx, X.shape[0])
        if C.shape[1] == 0:
            raise InFoldError(
                "ConfoundResidualizer was given zero confound columns; drop the step "
                "instead of residualising on nothing"
            )
        _check_fit_rows(X.shape[0], C.shape[1], error=InFoldError)
        self.coef_ = _fit_betas(_design(C), X)
        self.n_confounds_ = int(C.shape[1])
        return self

    def transform(self, X, *, ctx: FoldContext) -> np.ndarray:
        if self.coef_ is None:
            raise InFoldError("ConfoundResidualizer.transform called before fit")
        X = _check_X(X)
        C = self._confounds(ctx, X.shape[0])
        if C.shape[1] != self.n_confounds_:
            raise InFoldError(
                f"ctx.confounds has {C.shape[1]} columns but the residualiser was "
                f"fitted on {self.n_confounds_}"
            )
        return X - _design(C) @ self.coef_
