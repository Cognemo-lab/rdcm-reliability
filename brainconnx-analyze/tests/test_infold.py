"""In-fold pipeline: FoldContext slicing, the ReliabilityFilter, leakage safety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from bcx_analyze.core.dataset import AnalysisDataset
from bcx_analyze.core.infold import (
    FoldContext,
    InFoldError,
    InFoldPipeline,
    ReliabilityFilter,
    SklearnStep,
    slice_context,
)
from bcx_analyze.core.models import make_model


def _dataset(X, y, groups, aux=None, confounds=None):
    n, p = X.shape
    return AnalysisDataset(
        X=X, y=np.asarray(y), groups=np.asarray(groups, dtype=object),
        aux=aux or {}, confounds=confounds,
        feature_meta=pd.DataFrame(index=pd.Index([f"f{j}" for j in range(p)], name="feature_id")),
        sample_meta=pd.DataFrame({"subject_id": list(groups)}),
        task="classification",
    )


# --- slice_context ----------------------------------------------------------

def test_slice_context_slices_every_aux_channel_and_confounds():
    n, p = 6, 4
    X = np.arange(n * p, dtype=float).reshape(n, p)
    aux = {"half1": X + 100, "half2": X + 200}
    confounds = np.arange(n * 2, dtype=float).reshape(n, 2)
    ds = _dataset(X, [0, 1, 0, 1, 0, 1], [f"S{i}" for i in range(n)], aux=aux, confounds=confounds)

    idx = np.array([0, 2, 4])
    ctx = slice_context(ds, idx, fold_id=3, is_permutation=True)

    assert ctx.fold_id == 3 and ctx.is_permutation is True
    np.testing.assert_array_equal(ctx.confounds, confounds[idx])
    np.testing.assert_array_equal(ctx.aux["half1"], aux["half1"][idx])
    np.testing.assert_array_equal(ctx.aux["half2"], aux["half2"][idx])


def test_slice_context_handles_no_confounds():
    ds = _dataset(np.zeros((4, 2)), [0, 1, 0, 1], list("abcd"))
    ctx = slice_context(ds, np.array([0, 1]), fold_id=0)
    assert ctx.confounds is None and ctx.aux == {}


# --- ReliabilityFilter selection --------------------------------------------

def _ctx_with_halves(h1, h2):
    return FoldContext(fold_id=0, aux={"half1": h1, "half2": h2})


def _staircase_halves(n_subj=8, n_feat=5):
    """h1=0, h2[:,j]=j → SEM increases with feature index (feature 0 perfectly reliable)."""
    h1 = np.zeros((n_subj, n_feat))
    h2 = np.tile(np.arange(n_feat, dtype=float), (n_subj, 1))
    return h1, h2


def test_reliability_filter_top_k_selects_exactly_k_lowest_sem():
    h1, h2 = _staircase_halves(n_feat=5)
    filt = ReliabilityFilter(criterion="sem", top_k=2).fit(None, None, ctx=_ctx_with_halves(h1, h2))
    assert filt.n_selected_ == 2
    np.testing.assert_array_equal(filt.mask_, [True, True, False, False, False])


def test_reliability_filter_threshold_keeps_sem_at_or_below():
    h1, h2 = _staircase_halves(n_feat=5)          # SEM = [0, .707, 1.414, 2.12, 2.83]
    filt = ReliabilityFilter(criterion="sem", threshold=1.0).fit(None, None, ctx=_ctx_with_halves(h1, h2))
    np.testing.assert_array_equal(filt.mask_, [True, True, False, False, False])


def test_reliability_filter_nan_never_kept():
    filt = ReliabilityFilter(criterion="sem", top_k=2)
    mask = filt._select(np.array([0.0, np.nan, 1.0, 2.0]))
    np.testing.assert_array_equal(mask, [True, False, True, False])   # NaN excluded

    filt_t = ReliabilityFilter(criterion="sem", threshold=5.0)
    mask_t = filt_t._select(np.array([0.5, np.nan, 0.8]))
    np.testing.assert_array_equal(mask_t, [True, False, True])


def test_reliability_filter_empty_mask_raises():
    h1, h2 = _staircase_halves(n_feat=5)
    with pytest.raises(InFoldError, match="selected no features"):
        ReliabilityFilter(criterion="sem", threshold=-1.0).fit(None, None, ctx=_ctx_with_halves(h1, h2))


def test_reliability_filter_requires_exactly_one_criterion():
    with pytest.raises(InFoldError, match="exactly one"):
        ReliabilityFilter(top_k=None, threshold=None)
    with pytest.raises(InFoldError, match="exactly one"):
        ReliabilityFilter(top_k=3, threshold=1.0)


def test_reliability_filter_missing_aux_raises():
    with pytest.raises(InFoldError, match="half1"):
        ReliabilityFilter(top_k=2).fit(None, None, ctx=FoldContext(fold_id=0, aux={}))


# --- the leakage guarantee --------------------------------------------------

def test_reliability_filter_ignores_test_subjects_no_leakage(make_paired):
    """Corrupting the aux halves of a fold's TEST subjects must not move the mask.

    The driver hands the filter only the train slice of the aux channels, so the
    fitted mask can depend on training data alone — the structural leakage guard.
    """
    ds = make_paired(n_subj=12, n_feat=8, with_aux=True, half_noise=0.5, seed=1)
    n = ds.X.shape[0]
    test_idx = np.array([0, n // 2])                     # one subject's two rows
    train_idx = np.array([i for i in range(n) if i not in set(test_idx.tolist())])

    clean = ReliabilityFilter(criterion="sem", top_k=4).fit(
        ds.X[train_idx], ds.y[train_idx], ctx=slice_context(ds, train_idx, 0)
    )

    # Wildly corrupt the aux halves of the held-out rows only.
    aux_bad = {k: v.copy() for k, v in ds.aux.items()}
    for k in aux_bad:
        aux_bad[k][test_idx] = 1e9
    ds_bad = _dataset(ds.X, ds.y, ds.groups, aux=aux_bad)

    corrupted = ReliabilityFilter(criterion="sem", top_k=4).fit(
        ds_bad.X[train_idx], ds_bad.y[train_idx], ctx=slice_context(ds_bad, train_idx, 0)
    )
    np.testing.assert_array_equal(clean.mask_, corrupted.mask_)


# --- pipeline threading -----------------------------------------------------

def test_pipeline_threads_ctx_and_reduces_then_predicts(make_paired):
    ds = make_paired(n_subj=16, n_feat=10, effect_feats=(0, 1, 2), effect=2.0,
                     with_aux=True, half_noise=0.2, seed=0)
    n = ds.X.shape[0]
    test_idx = np.array([0, n // 2])
    train_idx = np.array([i for i in range(n) if i not in set(test_idx.tolist())])

    pipe = InFoldPipeline(
        [ReliabilityFilter(criterion="sem", top_k=5), SklearnStep(StandardScaler())],
        make_model("logreg"),
    )
    pipe.fit(ds.X[train_idx], ds.y[train_idx], slice_context(ds, train_idx, 0))

    # selected_indices composes the filter mask back to original P (5 kept).
    sel = pipe.selected_indices(ds.n_features)
    assert sel.size == 5
    preds = pipe.predict(ds.X[test_idx], slice_context(ds, test_idx, 0))
    scores = pipe.decision_scores(ds.X[test_idx], slice_context(ds, test_idx, 0))
    assert preds.shape == (2,) and scores.shape == (2,)
