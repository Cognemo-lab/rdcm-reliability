"""The CV driver + CV-level permutation (D10, D11)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from bcx_analyze.core.cvperm import (
    cv_permutation_test,
    permute_labels_within_groups,
    run_cv,
)
from bcx_analyze.core.dataset import AnalysisDataset
from bcx_analyze.core.infold import InFoldPipeline, ReliabilityFilter, SklearnStep
from bcx_analyze.core.models import make_model


def _plain_pipeline():
    return InFoldPipeline([SklearnStep(StandardScaler())], make_model("logreg"))


def _dataset(X, y, groups, aux=None):
    n, p = X.shape
    return AnalysisDataset(
        X=X, y=np.asarray(y), groups=np.asarray(groups, dtype=object), aux=aux or {},
        feature_meta=pd.DataFrame(index=pd.Index([f"f{j}" for j in range(p)], name="feature_id")),
        sample_meta=pd.DataFrame({"subject_id": list(groups)}),
        task="classification",
    )


# --- permute_labels_within_groups -------------------------------------------

def test_permute_paired_keeps_one_zero_and_one_one_per_subject(make_paired):
    ds = make_paired(n_subj=15, n_feat=3)
    rng = np.random.default_rng(0)
    y_perm = permute_labels_within_groups(ds.y, ds.groups, rng)
    assert set(np.unique(y_perm)) == {0, 1}
    for g in np.unique(ds.groups):
        labels = y_perm[ds.groups == g]
        assert sorted(labels.tolist()) == [0, 1]         # exactly one of each


def test_permute_unpaired_multi_row_keeps_single_label_per_subject():
    subs = [f"A{i}" for i in range(6)] + [f"B{i}" for i in range(6)]
    groups = np.array([s for s in subs for _ in range(2)], dtype=object)
    y = np.array([0] * 12 + [1] * 12)
    ds = _dataset(np.zeros((24, 2)), y, groups)
    rng = np.random.default_rng(1)
    y_perm = permute_labels_within_groups(ds.y, ds.groups, rng)
    for g in np.unique(ds.groups):
        assert np.unique(y_perm[ds.groups == g]).size == 1   # one label across the subject's rows
    # label multiset preserved (a relabelling, not a resample)
    assert sorted(y_perm.tolist()) == sorted(y.tolist())


def test_permute_is_seeded_and_reproducible(make_paired):
    ds = make_paired(n_subj=20, n_feat=3)
    a = permute_labels_within_groups(ds.y, ds.groups, np.random.default_rng(7))
    b = permute_labels_within_groups(ds.y, ds.groups, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


# --- run_cv -----------------------------------------------------------------

def test_run_cv_planted_effect_beats_chance(make_paired):
    ds = make_paired(n_subj=24, n_feat=12, effect_feats=(0, 1, 2, 3), effect=1.5,
                     subject_sd=0.5, seed=0)
    res = run_cv(ds, _plain_pipeline)
    assert res.design == "paired"
    assert len(res.fold_table) == 24                     # leave-one-subject-out
    assert res.pooled["bac"] > 0.75
    # no filter → every feature "selected" in every fold
    np.testing.assert_allclose(res.selection_frequency, 1.0)


def test_run_cv_null_is_near_chance_and_not_significant(make_paired):
    ds = make_paired(n_subj=24, n_feat=12, effect=0.0, seed=3)
    res = run_cv(ds, _plain_pipeline)
    assert 0.3 <= res.pooled["bac"] <= 0.7

    perm = cv_permutation_test(ds, _plain_pipeline, n_permutations=30, seed=0)
    assert perm.p_perm > 0.05


def test_run_cv_reports_filter_selection(make_paired):
    ds = make_paired(n_subj=16, n_feat=10, effect_feats=(0, 1), effect=1.5,
                     with_aux=True, half_noise=0.3, seed=2)

    def build():
        return InFoldPipeline(
            [ReliabilityFilter(criterion="sem", top_k=4), SklearnStep(StandardScaler())],
            make_model("logreg"),
        )

    res = run_cv(ds, build)
    assert (res.fold_table["n_selected"] == 4).all()
    assert res.selection_frequency.max() <= 1.0
    assert res.selection_frequency.sum() > 0
    # mean_coef is NaN for never-selected features, finite where selected
    finite = np.isfinite(res.mean_coef)
    assert finite.any()
    assert np.all(res.selection_frequency[~finite] == 0.0)


# --- cv_permutation_test ----------------------------------------------------

def test_cv_permutation_deterministic_same_seed(make_paired):
    ds = make_paired(n_subj=16, n_feat=8, effect_feats=(0, 1), effect=1.0, seed=1)
    a = cv_permutation_test(ds, _plain_pipeline, n_permutations=10, seed=42)
    b = cv_permutation_test(ds, _plain_pipeline, n_permutations=10, seed=42)
    np.testing.assert_array_equal(a.null_bac, b.null_bac)
    np.testing.assert_array_equal(a.null_auc, b.null_auc)
    assert a.p_perm == b.p_perm


def test_cv_permutation_persists_both_statistics(make_paired):
    ds = make_paired(n_subj=14, n_feat=6, effect_feats=(0,), effect=1.0, seed=5)
    perm = cv_permutation_test(ds, _plain_pipeline, n_permutations=12, seed=0)
    assert perm.null_bac.shape == (12,)
    assert perm.null_auc.shape == (12,)
    assert perm.statistic == "bac"
    assert 0 < perm.p_perm <= 1
