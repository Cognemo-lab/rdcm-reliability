"""Synthetic AnalysisDataset factories for the core-stats tests.

Built directly (not through the bundle loader) so the core modules are tested in
isolation from the connectivity adapter — mirroring the fixture style of
``test_features.py`` but one layer down.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.core.dataset import AnalysisDataset


def _dataset(X, y, groups, aux=None, feature_ids=None) -> AnalysisDataset:
    n, p = X.shape
    feature_ids = feature_ids or [f"f{j:03d}" for j in range(p)]
    feature_meta = pd.DataFrame(index=pd.Index(feature_ids, name="feature_id"))
    sample_meta = pd.DataFrame({"subject_id": list(groups)})
    return AnalysisDataset(
        X=X, y=np.asarray(y), groups=np.asarray(groups, dtype=object),
        aux=aux or {}, feature_meta=feature_meta, sample_meta=sample_meta,
        task="classification",
    )


def pytest_configure(config):
    """Silence the D32 ``MotionWarning`` suite-wide — that one class only.

    Every runner warns once per run when ``settings.motion_covariate`` is unset,
    which is nearly every pre-D32 test. The filter names the exact class (not
    ``UserWarning``), and ``pytest.warns`` still sees it: inside a
    ``pytest.warns`` block every warning is recorded regardless of filters.
    """
    config.addinivalue_line(
        "filterwarnings", "ignore::bcx_analyze.connectivity.covariates.MotionWarning"
    )


@pytest.fixture
def make_paired():
    """Factory: a paired two-condition dataset with a planted effect + split-half aux.

    Each subject has a baseline; two conditions are noisy draws around it, with a
    fixed ``effect`` added to ``effect_feats`` in condition 1. Optional split-half
    aux channels (``half1``/``half2``) are two further noisy measurements of each
    sample, with ``half_noise`` controlling reliability (0 → identical halves).
    """
    def _make(*, n_subj=24, n_feat=10, effect_feats=(), effect=0.0, seed=0,
              subject_sd=1.0, session_sd=0.3, with_aux=False, half_noise=0.0):
        rng = np.random.default_rng(seed)
        subs = [f"S{i:03d}" for i in range(n_subj)]
        base = rng.standard_normal((n_subj, n_feat)) * subject_sd
        cond0 = base + rng.standard_normal((n_subj, n_feat)) * session_sd
        cond1 = base + rng.standard_normal((n_subj, n_feat)) * session_sd
        cond1[:, list(effect_feats)] += effect
        X = np.vstack([cond0, cond1])
        y = np.array([0] * n_subj + [1] * n_subj)
        groups = np.array(subs + subs, dtype=object)
        aux = None
        if with_aux:
            aux = {
                "half1": X + rng.standard_normal(X.shape) * half_noise,
                "half2": X + rng.standard_normal(X.shape) * half_noise,
            }
        return _dataset(X, y, groups, aux=aux)
    return _make


@pytest.fixture
def make_unpaired():
    """Factory: an unpaired (disjoint-subject) two-group dataset with a planted effect."""
    def _make(*, n0=15, n1=18, n_feat=10, effect_feats=(), effect=0.0, seed=0):
        rng = np.random.default_rng(seed)
        g0 = [f"A{i:03d}" for i in range(n0)]
        g1 = [f"B{i:03d}" for i in range(n1)]
        X0 = rng.standard_normal((n0, n_feat))
        X1 = rng.standard_normal((n1, n_feat))
        X1[:, list(effect_feats)] += effect
        X = np.vstack([X0, X1])
        y = np.array([0] * n0 + [1] * n1)
        groups = np.array(g0 + g1, dtype=object)
        return _dataset(X, y, groups)
    return _make


@pytest.fixture
def dataset_factory():
    """Low-level factory exposing ``_dataset`` for bespoke arrays."""
    return _dataset
