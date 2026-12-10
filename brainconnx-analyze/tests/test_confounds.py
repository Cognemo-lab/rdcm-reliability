"""Confound residualisation (D6): residualize, ConfoundResidualizer, in-fold + CV use."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from bcx_analyze.core.confounds import ConfoundResidualizer, residualize
from bcx_analyze.core.cvperm import cv_permutation_test, run_cv
from bcx_analyze.core.infold import (
    FoldContext,
    InFoldError,
    InFoldPipeline,
    ReliabilityFilter,
    SklearnStep,
    slice_context,
)
from bcx_analyze.core.models import make_model


def _corr(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def _planted(n=60, p=5, noise=0.0, seed=0):
    """X = c·b + signal + noise; returns X, c (n,), signal (n,p)."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(n)
    b = rng.uniform(0.5, 2.0, size=p)
    signal = rng.standard_normal((n, p))
    X = np.outer(c, b) + signal + rng.standard_normal((n, p)) * noise
    return X, c, signal


# --- residualize -------------------------------------------------------------

def test_residualize_removes_planted_confound_keeps_signal():
    X, c, signal = _planted(noise=0.0)
    R = residualize(X, c)
    for j in range(X.shape[1]):
        assert abs(_corr(R[:, j], c)) < 1e-8
        assert _corr(R[:, j], signal[:, j]) > 0.9
    assert R.shape == X.shape
    np.testing.assert_allclose(R.mean(axis=0), 0.0, atol=1e-10)   # intercept in design


def test_residualize_accepts_2d_confounds_and_orthogonalises_each():
    rng = np.random.default_rng(1)
    C = rng.standard_normal((80, 3))
    X = C @ rng.standard_normal((3, 4)) + rng.standard_normal((80, 4))
    R = residualize(X, C)
    for k in range(3):
        for j in range(4):
            assert abs(_corr(R[:, j], C[:, k])) < 1e-8


def test_residualize_zero_column_confounds_returns_X_unchanged():
    X, _, _ = _planted()
    X = X + 5.0                                      # non-zero mean: must NOT be demeaned
    R = residualize(X, np.empty((X.shape[0], 0)))
    np.testing.assert_array_equal(R, X)
    assert R.mean() != pytest.approx(0.0)


def test_residualize_non_finite_confounds_raise():
    X, c, _ = _planted()
    c = c.copy()
    c[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        residualize(X, c)
    c[3] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        residualize(X, c)


def test_residualize_non_finite_X_raises():
    X, c, _ = _planted()
    X = X.copy()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="X contains non-finite"):
        residualize(X, c)


def test_residualize_shape_mismatch_raises():
    X, c, _ = _planted()
    with pytest.raises(ValueError, match="rows"):
        residualize(X, c[:-1])


def test_residualize_fit_on_uses_only_those_rows():
    X, c, _ = _planted(n=50)
    fit_rows = np.arange(0, 30)
    held = np.arange(30, 50)
    R_clean = residualize(X, c, fit_on=fit_rows)

    # Corrupt the held-out rows: betas fitted on fit_rows must not move.
    X2, c2 = X.copy(), c.copy()
    X2[held] += 100.0
    c2[held] = 1e3
    R_corrupt = residualize(X2, c2, fit_on=fit_rows)
    np.testing.assert_allclose(R_corrupt[fit_rows], R_clean[fit_rows])

    # ...whereas the full fit does change under the corruption.
    R_full_clean = residualize(X, c)
    R_full_corrupt = residualize(X2, c2)
    assert not np.allclose(R_full_corrupt[fit_rows], R_full_clean[fit_rows])


# --- ConfoundResidualizer ---------------------------------------------------

def test_residualizer_fit_ignores_test_rows_no_leakage():
    X, c, _ = _planted(n=40, p=3)
    C = c[:, None]
    train = np.arange(0, 28)
    test = np.arange(28, 40)

    clean = ConfoundResidualizer().fit(X[train], None, ctx=FoldContext(0, confounds=C[train]))

    X2, C2 = X.copy(), C.copy()
    X2[test] += 1e3
    C2[test] = -1e3
    corrupt = ConfoundResidualizer().fit(X2[train], None, ctx=FoldContext(0, confounds=C2[train]))

    np.testing.assert_array_equal(clean.coef_, corrupt.coef_)
    assert clean.coef_.shape == (2, 3)
    assert clean.n_confounds_ == 1


def test_residualizer_transform_uses_the_passed_slices_confounds():
    X, c, _ = _planted(n=40, p=3)
    C = c[:, None]
    train, test = np.arange(0, 28), np.arange(28, 40)
    step = ConfoundResidualizer().fit(X[train], None, ctx=FoldContext(0, confounds=C[train]))

    out = step.transform(X[test], ctx=FoldContext(0, confounds=C[test]))
    D_test = np.column_stack([np.ones(test.size), C[test]])
    expected = X[test] - D_test @ step.coef_
    np.testing.assert_allclose(out, expected)

    # And the hand OLS on the train slice reproduces coef_.
    D_train = np.column_stack([np.ones(train.size), C[train]])
    beta = np.linalg.solve(D_train.T @ D_train, D_train.T @ X[train])
    np.testing.assert_allclose(step.coef_, beta, atol=1e-10)


def test_residualizer_missing_confounds_raises_infold_error():
    X, _, _ = _planted(n=10, p=2)
    with pytest.raises(InFoldError, match="did not attach covariates"):
        ConfoundResidualizer().fit(X, None, ctx=FoldContext(0, confounds=None))


def test_residualizer_never_reads_y():
    X, c, _ = _planted(n=30, p=2)
    ctx = FoldContext(0, confounds=c[:, None])
    a = ConfoundResidualizer().fit(X, np.zeros(30), ctx=ctx)
    b = ConfoundResidualizer().fit(X, np.arange(30) * 1e6, ctx=ctx)
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_residualizer_transform_before_fit_raises():
    X, c, _ = _planted(n=10, p=2)
    with pytest.raises(InFoldError, match="before fit"):
        ConfoundResidualizer().transform(X, ctx=FoldContext(0, confounds=c[:, None]))


# --- in-fold pipeline --------------------------------------------------------

def _with_confounds(ds, C):
    return dataclasses.replace(ds, confounds=np.asarray(C, dtype=float))


def test_pipeline_residualizer_first_runs_end_to_end(make_paired):
    ds = make_paired(n_subj=16, n_feat=10, effect_feats=(0, 1), effect=1.5, seed=2,
                     with_aux=True, half_noise=0.2)
    rng = np.random.default_rng(0)
    ds = _with_confounds(ds, rng.standard_normal((ds.n_samples, 2)))

    def build():
        return InFoldPipeline(
            [ConfoundResidualizer(), ReliabilityFilter(top_k=5), SklearnStep(StandardScaler())],
            make_model("logreg"),
        )

    res = run_cv(ds, build)
    assert len(res.fold_table) == 16                       # LOGO over subjects
    assert (res.fold_table["n_selected"] == 5).all()
    assert np.isfinite(res.pooled["bac"])
    # selected_indices: residualiser has no mask_, so the filter mask maps cleanly.
    pipe = build()
    idx = np.arange(ds.n_samples)
    pipe.fit(ds.X, ds.y, slice_context(ds, idx, 0))
    sel = pipe.selected_indices(ds.n_features)
    assert sel.size == 5 and set(sel) <= set(range(ds.n_features))
    np.testing.assert_array_equal(sel, np.where(pipe.steps[1].mask_)[0])
    assert pipe.estimator.coef_.shape[1] == 5


def _confound_only_dataset(dataset_factory, n_subj=20, p=8, seed=0):
    """Paired dataset where the ONLY class signal is a confound-driven shift.

    c is higher in condition 1 for every subject; X depends on c only (plus
    subject baseline + noise). Without adjustment the classifier reads the shift
    off X; after residualising on c there is nothing left to separate the classes.
    """
    rng = np.random.default_rng(seed)
    subs = [f"S{i:03d}" for i in range(n_subj)]
    base = rng.standard_normal((n_subj, p))
    c0 = rng.standard_normal(n_subj)
    c1 = c0 + 3.0                                            # condition-linked confound
    b = rng.uniform(1.0, 2.0, size=p)
    X0 = base + np.outer(c0, b) + rng.standard_normal((n_subj, p)) * 0.3
    X1 = base + np.outer(c1, b) + rng.standard_normal((n_subj, p)) * 0.3
    X = np.vstack([X0, X1])
    y = np.array([0] * n_subj + [1] * n_subj)
    groups = np.array(subs + subs, dtype=object)
    ds = dataset_factory(X, y, groups)
    return _with_confounds(ds, np.concatenate([c0, c1])[:, None])


def _scaled_logreg(adjust: bool):
    def build():
        steps = ([ConfoundResidualizer()] if adjust else []) + [SklearnStep(StandardScaler())]
        return InFoldPipeline(steps, make_model("logreg"))
    return build


def test_run_cv_confound_driven_signal_vanishes_after_residualisation(dataset_factory):
    ds = _confound_only_dataset(dataset_factory)
    raw = run_cv(ds, _scaled_logreg(adjust=False))
    adj = run_cv(ds, _scaled_logreg(adjust=True))
    assert raw.pooled["bac"] > 0.85
    assert adj.pooled["bac"] < 0.65


def test_cv_permutation_test_with_residualiser_reports_null_result(dataset_factory):
    ds = _confound_only_dataset(dataset_factory, n_subj=16, seed=3)
    res = cv_permutation_test(ds, _scaled_logreg(adjust=True), n_permutations=12, seed=0)
    assert res.observed.pooled["bac"] < 0.65
    assert res.p_perm > 0.05
    assert res.null_bac.shape == (12,)
