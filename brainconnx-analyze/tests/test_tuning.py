"""core.tuning — grid, outer sweep, nested CV and its leakage boundary (D27)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from bcx_analyze.core.cv import make_splitter
from bcx_analyze.core.cvperm import permute_labels_within_groups, run_cv
from bcx_analyze.core.infold import InFoldPipeline, ReliabilityFilter, SklearnStep
from bcx_analyze.core.models import make_model
from bcx_analyze.core.tuning import (
    NESTED_FOLD_COLUMNS,
    SWEEP_COLUMNS,
    NestedCVResult,
    TuningError,
    make_grid,
    nested_cv,
    sweep_cv,
)


# --- fixtures ------------------------------------------------------------------

def _build_for(params, *, extra_steps=()):
    """The tuning core's contract: one grid point → a zero-arg fresh-pipeline factory."""
    top_k, C = int(params["top_k"]), float(params["C"])

    def build():
        steps = [*extra_steps(), ReliabilityFilter(criterion="sem", top_k=top_k),
                 SklearnStep(StandardScaler())] if extra_steps else \
                [ReliabilityFilter(criterion="sem", top_k=top_k), SklearnStep(StandardScaler())]
        return InFoldPipeline(steps, make_model("logreg", C=C))

    return build


def _reliable_signal_dataset(dataset_factory, *, n_subj, n_feat, k, effect, seed,
                             signal_half_noise=0.1, noise_half_noise=2.0, with_rowid=False):
    """Paired dataset where the planted effect lives in the ``k`` MOST reliable features.

    Features ``0..k-1`` carry the effect and near-identical split halves (low
    SEM); the rest are pure noise with very noisy halves (high SEM). A SEM
    ``top_k=k`` filter therefore selects exactly the signal features.
    """
    rng = np.random.default_rng(seed)
    subs = [f"S{i:03d}" for i in range(n_subj)]
    base = rng.standard_normal((n_subj, n_feat))
    cond0 = base + rng.standard_normal((n_subj, n_feat)) * 0.3
    cond1 = base + rng.standard_normal((n_subj, n_feat)) * 0.3
    cond1[:, :k] += effect
    X = np.vstack([cond0, cond1])
    y = np.array([0] * n_subj + [1] * n_subj)
    groups = np.array(subs + subs, dtype=object)
    half_sd = np.full(n_feat, noise_half_noise)
    half_sd[:k] = signal_half_noise
    aux = {
        "half1": X + rng.standard_normal(X.shape) * half_sd,
        "half2": X + rng.standard_normal(X.shape) * half_sd,
    }
    if with_rowid:
        aux["rowid"] = np.repeat(np.arange(X.shape[0])[:, None], n_feat, axis=1)
    return dataset_factory(X, y, groups, aux=aux)


# --- make_grid -----------------------------------------------------------------

def test_make_grid_order_none_clipping_and_dedup():
    grid = make_grid((100, None, 5, 10), (1.0, 0.1), n_features=8)
    # ascending top_k (outer), ascending C (inner); 100 and None both clip to 8,
    # the duplicate is dropped keeping the FIRST (100 came before None in input)
    assert [(g["top_k"], g["C"]) for g in grid] == [(5, 0.1), (5, 1.0), (8, 0.1), (8, 1.0)]
    assert [g["top_k_requested"] for g in grid] == [5, 5, 100, 100]

    grid = make_grid((None,), (1.0,), n_features=17)
    assert grid == [{"top_k": 17, "C": 1.0, "top_k_requested": None}]

    grid = make_grid((25, 50, 100, 250, 500, 1000, 2000, None), (0.01, 0.1, 1.0, 10.0), 56)
    assert [g["top_k"] for g in grid[::4]] == [25, 50, 56]
    assert len(grid) == 12
    assert grid[8]["top_k_requested"] == 100          # first of the clipped-to-56 group


@pytest.mark.parametrize("bad", [dict(top_k_grid=(), C_grid=(1.0,)),
                                 dict(top_k_grid=(5,), C_grid=()),
                                 dict(top_k_grid=(0,), C_grid=(1.0,)),
                                 dict(top_k_grid=(5,), C_grid=(0.0,)),
                                 dict(top_k_grid=(5,), C_grid=(-1.0,))])
def test_make_grid_rejects_bad_input(bad):
    with pytest.raises(TuningError):
        make_grid(**bad, n_features=10)


# --- run_cv splitter override ---------------------------------------------------

def test_run_cv_splitter_none_is_identical_to_derived_splitter(make_paired):
    ds = make_paired(n_subj=12, n_feat=8, effect_feats=(0, 1), effect=1.5,
                     with_aux=True, half_noise=0.3, seed=2)
    build = _build_for({"top_k": 4, "C": 1.0})
    a = run_cv(ds, build)
    explicit, _ = make_splitter(ds.groups, ds.y, n_splits=5)
    b = run_cv(ds, build, splitter=explicit)
    pd.testing.assert_frame_equal(a.fold_table, b.fold_table)
    pd.testing.assert_frame_equal(a.oof, b.oof)
    assert a.pooled == b.pooled and a.design == b.design == "paired"


def test_run_cv_splitter_override_is_used(make_paired):
    ds = make_paired(n_subj=12, n_feat=8, effect_feats=(0, 1), effect=1.5,
                     with_aux=True, half_noise=0.3, seed=2)
    res = run_cv(ds, _build_for({"top_k": 4, "C": 1.0}), splitter=GroupKFold(n_splits=3))
    assert len(res.fold_table) == 3                     # not the 12 LOSO folds
    assert res.design == "paired"                      # design still detected


# --- sweep_cv --------------------------------------------------------------------

def test_sweep_cv_one_row_per_grid_point_with_pinned_columns(make_paired):
    P = 520
    ds = make_paired(n_subj=14, n_feat=P, effect_feats=(0, 1, 2), effect=2.0,
                     subject_sd=0.5, with_aux=True, half_noise=0.3, seed=0)
    grid = make_grid((10, 500, None), (1.0,), n_features=P)
    sweep = sweep_cv(ds, _build_for, grid)

    assert list(sweep.columns) == list(SWEEP_COLUMNS)
    assert len(sweep) == len(grid) == 3
    assert sweep["top_k"].tolist() == [10, 500, 520]
    np.testing.assert_allclose(sweep["n_selected_mean"], [10, 500, 520])   # == min(top_k, P)
    assert (sweep["n_folds"] == 14).all()
    assert ((sweep[["acc", "bac"]] >= 0) & (sweep[["acc", "bac"]] <= 1)).all().all()
    assert np.isfinite(sweep["bac_fold_sd"]).all()
    # the fixed placeholder reference row (500, 1.0) is present when the grid carries it
    ref = sweep[(sweep["top_k"] == 500) & (sweep["C"] == 1.0)]
    assert len(ref) == 1


# --- nested_cv: leakage boundary (a, b) ----------------------------------------

class _Recorder:
    """An InFoldStep that records which global rows it was fitted on / transformed.

    Row identity travels in the ``rowid`` aux channel, which the driver slices to
    the fold exactly like the split halves — so whatever rows the step sees are,
    by construction, the rows the reliability filter would see.
    """

    log: list[dict] = []

    def fit(self, X, y=None, *, ctx):
        self.fit_rows = set(ctx.aux["rowid"][:, 0].tolist())
        self.entry = {"fit": self.fit_rows, "transform": set()}
        _Recorder.log.append(self.entry)
        return self

    def transform(self, X, *, ctx):
        rows = set(ctx.aux["rowid"][:, 0].tolist())
        if rows != self.fit_rows:
            self.entry["transform"] |= rows
        return X


def test_nested_inner_folds_never_see_an_outer_test_row_and_keep_subjects_whole(dataset_factory):
    ds = _reliable_signal_dataset(dataset_factory, n_subj=8, n_feat=12, k=3, effect=1.5,
                                  seed=0, with_rowid=True)
    _Recorder.log = []
    grid = make_grid((3, 6), (1.0,), n_features=12)

    def build_for(params):
        return _build_for(params, extra_steps=lambda: [_Recorder()])

    res = nested_cv(ds, build_for, grid, n_splits_inner=3)
    all_rows = set(range(ds.n_samples))
    n_outer = len(res.fold_table)
    assert n_outer == 8                                   # paired → LOSO

    # Walk the fit log in order: inner pipelines accumulate until the outer refit
    # (the one pipeline whose fit ∪ predict rows is the whole dataset) closes the
    # outer fold. Its predict rows ARE the outer test rows.
    refits, pending = 0, []
    for entry in _Recorder.log:
        seen = entry["fit"] | entry["transform"]
        if seen == all_rows:
            refits += 1
            test_rows = entry["transform"]
            assert len(test_rows) == 2 and not (entry["fit"] & test_rows)
            assert pending, "an outer refit must be preceded by inner fits"
            for inner in pending:                         # (a) leakage boundary
                assert not (inner["fit"] & test_rows)
                assert not (inner["transform"] & test_rows)
                assert inner["fit"] | inner["transform"] == all_rows - test_rows
            pending = []
        else:
            pending.append(entry)
    assert refits == n_outer and not pending
    # grid × inner folds fits per outer fold, plus one refit
    assert len(_Recorder.log) == n_outer * (len(grid) * 3 + 1)

    # (b) a subject's two rows never straddle an inner train/test split
    for entry in _Recorder.log:
        g_fit = set(ds.groups[sorted(entry["fit"])].tolist())
        g_pred = set(ds.groups[sorted(entry["transform"])].tolist())
        assert not (g_fit & g_pred)


# --- nested_cv: recovers k, honest BAC (c) --------------------------------------

def test_nested_cv_recovers_feature_budget_and_beats_chance(dataset_factory):
    k = 4
    ds = _reliable_signal_dataset(dataset_factory, n_subj=16, n_feat=40, k=k, effect=1.5, seed=1)
    grid = make_grid((2, 4, 8, 20, None), (0.1, 1.0), n_features=40)
    res = nested_cv(ds, _build_for, grid, n_splits_inner=3)

    assert isinstance(res, NestedCVResult)
    assert list(res.fold_table.columns) == list(NESTED_FOLD_COLUMNS)
    assert res.design == "paired" and res.n_splits_inner == 3 and res.select_by == "bac"
    assert len(res.fold_table) == 16
    assert (res.fold_table["n_selected"] == res.fold_table["chosen_top_k"]).all()
    # the choice concentrates at k (median) and rarely reaches the noisy budgets
    assert res.fold_table["chosen_top_k"].median() == k
    assert (res.fold_table["chosen_top_k"] <= 2 * k).mean() >= 0.75
    assert res.choices["top_k"].get(k, 0) >= 8                      # ≥ half the folds chose k
    assert res.pooled["bac"] > 0.75
    assert sum(res.choices["top_k"].values()) == 16
    assert sum(res.choices["C"].values()) == 16
    assert set(res.pooled) == {"acc", "sensitivity", "specificity", "bac", "auc"}


def test_nested_cv_ties_go_to_the_earlier_grid_point(dataset_factory):
    # Identical grid points (same top_k, different C that changes nothing here is
    # not guaranteed), so make the grid literally degenerate via a build_for that
    # ignores C: inner scores tie exactly, the smaller-C (earlier) point must win.
    ds = _reliable_signal_dataset(dataset_factory, n_subj=8, n_feat=10, k=3, effect=1.5, seed=3)
    grid = make_grid((3,), (0.1, 1.0, 10.0), n_features=10)

    def build_for(params):
        return _build_for({"top_k": params["top_k"], "C": 1.0})   # C ignored → exact ties

    res = nested_cv(ds, build_for, grid, n_splits_inner=3)
    assert (res.fold_table["chosen_C"] == 0.1).all()
    assert res.choices["C"] == {0.1: 8}


# --- nested_cv: leakage control (d) --------------------------------------------

def test_nested_cv_permuted_labels_sit_at_chance(dataset_factory):
    """Tuning cannot manufacture accuracy: under a within-subject label swap the
    nested pooled BAC stays near 0.5 even though the inner search is free to pick
    the best-looking grid point."""
    ds = _reliable_signal_dataset(dataset_factory, n_subj=30, n_feat=30, k=4, effect=1.5, seed=5)
    y_perm = permute_labels_within_groups(ds.y, ds.groups, np.random.default_rng(11))
    assert not np.array_equal(y_perm, ds.y)
    ds_null = dataclasses.replace(ds, y=y_perm)
    grid = make_grid((2, 8, None), (0.1, 1.0), n_features=30)
    res = nested_cv(ds_null, _build_for, grid, n_splits_inner=3)
    assert len(res.fold_table) == 30
    assert 0.3 <= res.pooled["bac"] <= 0.7


# --- nested_cv: unpaired path (e) ----------------------------------------------

def test_nested_cv_unpaired_runs_with_groupkfold_inner(make_unpaired):
    ds = make_unpaired(n0=12, n1=14, n_feat=10, effect_feats=(0, 1), effect=1.5, seed=0)
    rng = np.random.default_rng(0)
    ds = dataclasses.replace(ds, aux={
        "half1": ds.X + rng.standard_normal(ds.X.shape) * 0.3,
        "half2": ds.X + rng.standard_normal(ds.X.shape) * 0.3,
    })
    grid = make_grid((3, None), (1.0,), n_features=10)
    res = nested_cv(ds, _build_for, grid, n_splits_outer=4, n_splits_inner=3)
    assert res.design == "unpaired"
    assert len(res.fold_table) == 4
    assert res.fold_table["n_test"].sum() == 26
    assert sum(res.choices["top_k"].values()) == 4


def test_nested_cv_rejects_bad_select_by_and_too_few_inner_groups(make_paired):
    ds = make_paired(n_subj=4, n_feat=6, with_aux=True, seed=0)
    grid = make_grid((3,), (1.0,), n_features=6)
    with pytest.raises(TuningError, match="select_by"):
        nested_cv(ds, _build_for, grid, select_by="f1")
    with pytest.raises(TuningError, match="n_splits_inner"):
        nested_cv(ds, _build_for, grid, n_splits_inner=5)   # 3 train subjects < 5
