"""core.cvregress — nested, repeated, grouped CV of kernel ridge + the whole-pipeline permutation test (D35).

All synthetic and seeded. The unit tests use few repeats (2) and few permutations (19,
so the smallest attainable p is 1/20 = 0.05); the method is the same at the defaults.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.core import cvregress
from bcx_analyze.core.cvregress import (
    FOLD_COLUMNS,
    METRIC_COLUMNS,
    NULL_COLUMNS,
    PREDICTION_COLUMNS,
    SUMMARY_COLUMNS,
    CVRegressionError,
    CVRidgeConfig,
    cv_ridge,
    fold_plan,
    grouped_kfold,
    r2_oos,
)
from bcx_analyze.core.dataset import AnalysisDataset

FAST = dict(n_repeats=2)
N_PERM = 19


def _ds(X, *, C=None, aux=None, groups=None):
    n, p = X.shape
    groups = np.array([f"P{i:03d}" for i in range(n)], dtype=object) if groups is None else groups
    return AnalysisDataset(
        X=X, groups=groups, y=np.zeros(n),
        feature_meta=pd.DataFrame(index=pd.Index([f"f{j}" for j in range(p)], name="feature_id")),
        sample_meta=pd.DataFrame({"subject_id": [str(g) for g in groups]}),
        task="regression", confounds=C, aux=aux or {},
    )


def _signal(n, p, seed, noise=0.5):
    """``y = X w + e`` with a known ``w``: features share one latent source (a diffuse effect), ``w ∝ v``.

    ``X = 0.5 u vᵀ + E``; ``w = v / (0.5 |v|²)`` so ``X w = u + E w`` (``E w`` tiny for large p).
    The forward pattern ``Cov(X, y) = Σ w ∝ v ∝ w``, so a correct Haufe pattern correlates with ``w``.
    """
    rng = np.random.default_rng(seed)
    u, v = rng.standard_normal(n), rng.standard_normal(p)
    X = 0.5 * np.outer(u, v) + rng.standard_normal((n, p))
    w = v / (0.5 * v @ v)
    return X, X @ w + noise * rng.standard_normal(n), w


# --- 1. known signal --------------------------------------------------------------------------------

@pytest.mark.parametrize("p", [50, 5000, 50000])
def test_known_linear_signal_is_predicted_and_the_pattern_recovers_w(p):
    X, y, w = _signal(40, p, seed=p)
    res = cv_ridge(_ds(X), y, config=CVRidgeConfig(**FAST), n_permutations=N_PERM)
    assert res.observed[0] > 0.4                               # clearly > 0
    assert res.p_perm[0] == pytest.approx(1 / (N_PERM + 1))     # the smallest p 19 permutations allow
    assert (res.metrics["r2"] > 0.3).all() and (res.metrics["r"] > 0.6).all()
    assert np.corrcoef(res.haufe_pattern[0], w)[0, 1] > 0.8
    assert (res.selection_frequency == 1).all()                 # no screening: every feature in every fit


@pytest.mark.parametrize("screening", ["univariate", "reliability"])
def test_signal_with_screening(screening):
    n, p = 40, 2000
    X, y, w = _signal(n, p, seed=3)
    rng = np.random.default_rng(4)
    aux = {"half1": X + 0.3 * rng.standard_normal((n, p)), "half2": X + 0.3 * rng.standard_normal((n, p))}
    cfg = CVRidgeConfig(screening=screening, top_k_grid=(50, 500, None), **FAST)
    res = cv_ridge(_ds(X, aux=aux), y, config=cfg, n_permutations=N_PERM)
    assert res.observed[0] > 0.4 and res.p_perm[0] == pytest.approx(0.05)
    assert res.top_k_options == (50, 500, None)
    f = res.folds
    assert set(f["n_selected"]) <= {50, 500, p}
    assert ((f["chosen_top_k"].isna()) == (f["n_selected"] == p)).all()
    sel = res.selection_frequency[0]
    assert ((sel >= 0) & (sel <= 1)).all() and sel.max() == 1
    if (f["n_selected"] < p).any():
        assert sel.min() < 1
    assert np.corrcoef(res.haufe_pattern[0], w)[0, 1] > 0.8


# --- 2. pure noise ----------------------------------------------------------------------------------

def test_pure_noise_scores_at_most_zero_and_p_is_not_piled_near_zero():
    """Over 40 seeds: the mean R² is ≤ 0 and the permutation p values are spread out — a cheap check
    (a uniform p on {0.05, …, 1} has mean 0.525 and P(p ≤ 0.1) = 0.1, so 40 draws give ~4 such; a
    leaky pipeline piles them at 0.05). Calibration at 200 seeds of this design (synthetic):
    mean p 0.511, P(p ≤ .05) = 0.055, P(p ≤ .10) = 0.11, mean R² −0.025."""
    r2, ps = [], []
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        X, y = rng.standard_normal((40, 300)), rng.standard_normal(40)
        res = cv_ridge(_ds(X), y, config=CVRidgeConfig(seed=seed, **FAST), n_permutations=N_PERM)
        r2.append(res.observed[0])
        ps.append(res.p_perm[0])
    assert np.mean(r2) <= 0
    assert 0.4 < np.mean(ps) < 0.65 and sum(p <= 0.1 for p in ps) <= 8


def _confounded_null_mean_p(n_seeds=40):
    """Mean p over seeds where a covariate drives y and X and X carries nothing beyond it (adjust_outcome=False)."""
    ps = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(5000 + seed)
        c = rng.standard_normal(40)
        X = rng.standard_normal((40, 100)) + np.outer(c, rng.standard_normal(100))
        y = c + 0.5 * rng.standard_normal(40)
        res = cv_ridge(_ds(X, C=c[:, None]), y, config=CVRidgeConfig(seed=seed, **FAST), n_permutations=N_PERM)
        ps.append(res.p_perm[0])
        assert res.null_scheme.startswith("freedman_lane")
    return float(np.mean(ps))


def test_the_null_with_covariates_is_calibrated_and_the_raw_shuffle_is_not(monkeypatch):
    """With covariates the null is Freedman–Lane-style (fitted + residual[π]); the raw outcome
    shuffle breaks the outcome–covariate link the observed outcome keeps. Under the null the mean
    p should be ~0.525 (uniform on {0.05, …, 1}): the Freedman–Lane-style null gives ~0.50, the raw
    shuffle ~0.33 (shown, so the test can fail). Synthetic calibration at 200 seeds: 0.52–0.54 vs
    0.33–0.36."""
    assert 0.42 < _confounded_null_mean_p() < 0.62
    monkeypatch.setattr(cvregress, "_permuted_outcomes", lambda Y, C, schedule: [Y[pi] for pi in schedule])
    assert _confounded_null_mean_p() < 0.4


def test_without_covariates_the_null_permutes_the_outcome_rows():
    rng = np.random.default_rng(3)
    Y = rng.standard_normal((40, 2))
    sched = cvregress.draw_schedule(40, 3, 0)
    for got, pi in zip(cvregress._permuted_outcomes(Y, None, sched), sched):
        np.testing.assert_array_equal(got, Y[pi])
    C = rng.standard_normal((40, 1))
    E = cvregress.residualize(Y, C)
    for got, pi in zip(cvregress._permuted_outcomes(Y, C, sched), sched):
        np.testing.assert_allclose(got, Y - E + E[pi], atol=1e-12)     # fitted part stays; one π for both columns


# --- 3. leakage guards ------------------------------------------------------------------------------

def test_screening_on_all_rows_leaks_and_in_fold_screening_does_not():
    """(a) An outcome unrelated to X, p ≫ n. Screening the top 20 features by |r| on ALL rows
    (then cross-validating) gives a clearly positive R² — the leak, shown so the test can fail —
    while the same screen inside every training fold gives R² ≤ 0."""
    rng = np.random.default_rng(7)
    n, p, k = 40, 5000, 20
    X, y = rng.standard_normal((n, p)), rng.standard_normal(n)
    Xc, yc = X - X.mean(0), y - y.mean()
    top = np.argsort(-np.abs(Xc.T @ yc / np.linalg.norm(Xc, axis=0)))[:k]
    leaky = cv_ridge(_ds(X[:, top]), y, config=CVRidgeConfig(**FAST), n_permutations=0)
    honest = cv_ridge(_ds(X), y, config=CVRidgeConfig(screening="univariate", top_k_grid=(k,), **FAST),
                      n_permutations=0)
    assert leaky.observed[0] > 0.3
    assert honest.observed[0] <= 0


class _Spies:
    """Records the rows each fit sees, per ``ctx.fold_id`` (= the outer fold the fit belongs to)."""

    def __init__(self):
        self.x: list[tuple[str, int, set]] = []       # (step, fold_id, row markers seen at fit)
        self.y: list[tuple[str, int, set]] = []       # (where, fold_id, outcome values seen)
        self.fold = None


def _install_spies(monkeypatch, spies: _Spies):
    def marker(a):
        return {int(round(v)) for v in np.asarray(a)[:, 0]}

    class SpyResidualizer(cvregress.ConfoundResidualizer):
        def fit(self, X, y=None, *, ctx):
            spies.x.append(("residualizer", ctx.fold_id, marker(X)))
            return super().fit(X, y, ctx=ctx)

    class SpyStep(cvregress.SklearnStep):
        def fit(self, X, y=None, *, ctx):
            spies.x.append(("scaler", ctx.fold_id, marker(X)))
            return super().fit(X, y, ctx=ctx)

    class SpyFilter(cvregress.ReliabilityFilter):
        def fit(self, X, y=None, *, ctx):
            spies.x.append(("reliability_filter", ctx.fold_id, marker(ctx.aux["half1"])))
            return super().fit(X, y, ctx=ctx)

    real_targets, real_grid, real_uni, real_resid = (cvregress._targets, cvregress._ridge_grid,
                                                      cvregress._univariate_kernels, cvregress.residualize)

    def targets(Ycols, fit, C, adjust):
        spies.fold = fit.fold_id
        return real_targets(Ycols, fit, C, adjust)

    def grid(K_all, n_tr, T_tr, alphas):
        spies.y.append(("ridge_and_tuning", spies.fold, set(np.round(T_tr[:, 0], 9))))
        return real_grid(K_all, n_tr, T_tr, alphas)

    def uni(fit, T_tr, ks):
        spies.y.append(("univariate_screen", fit.fold_id, set(np.round(T_tr[:, 0], 9))))
        return real_uni(fit, T_tr, ks)

    def resid(X, C, *, fit_on=None):
        spies.y.append(("outcome_adjustment", spies.fold, set(np.round(np.asarray(X)[fit_on, 0], 9))))
        return real_resid(X, C, fit_on=fit_on)

    monkeypatch.setattr(cvregress, "ConfoundResidualizer", SpyResidualizer)
    monkeypatch.setattr(cvregress, "SklearnStep", SpyStep)
    monkeypatch.setattr(cvregress, "ReliabilityFilter", SpyFilter)
    monkeypatch.setattr(cvregress, "_targets", targets)
    monkeypatch.setattr(cvregress, "_ridge_grid", grid)
    monkeypatch.setattr(cvregress, "_univariate_kernels", uni)
    monkeypatch.setattr(cvregress, "residualize", resid)


@pytest.mark.parametrize("variant", ["univariate", "covariates_reliability_adjusted"])
def test_outer_test_rows_never_reach_a_fit(monkeypatch, variant):
    """(b) Spies on every fitting step: the residualizer, the scaler, the reliability filter
    (row markers in X's / half1's first column), the outcome adjustment, the univariate screen and
    the ridge + inner tuning (the outcome values they receive; each person's outcome is unique).
    No fit of an outer fold ever sees a row of that fold's test part; the outer fits see exactly
    the outer training rows."""
    n, p = 40, 60
    rng = np.random.default_rng(11)
    X = rng.standard_normal((n, p))
    X[:, 0] = np.arange(n) + 1000                                # row marker
    y = np.arange(n) + 0.25 * rng.standard_normal(n)              # unique outcome per person
    if variant == "univariate":
        ds, cfg = _ds(X), CVRidgeConfig(screening="univariate", top_k_grid=(10, None), **FAST)
    else:
        half = X.copy()
        ds = _ds(X, C=rng.standard_normal((n, 2)), aux={"half1": half, "half2": half + 0.1})
        cfg = CVRidgeConfig(screening="reliability", top_k_grid=(10, None), adjust_outcome=True, **FAST)
    spies = _Spies()
    _install_spies(monkeypatch, spies)
    res = cv_ridge(ds, y, config=cfg, n_permutations=0)

    test_of, train_of = {}, {}
    for r in range(cfg.n_repeats):
        for f, (train, test) in enumerate(res.plan.outer[r]):
            test_of[res.plan.fold_id(r, f)], train_of[res.plan.fold_id(r, f)] = set(test), set(train)
    steps = {s for s, _, _ in spies.x}
    assert steps == ({"scaler"} if variant == "univariate" else {"residualizer", "scaler", "reliability_filter"})
    for step, fid, rows in spies.x:
        if step == "scaler" and variant != "univariate":
            continue                                             # sees residualized X: the marker is gone
        seen = {r - 1000 for r in rows}
        assert not seen & test_of[fid], (step, fid)
        assert seen <= train_of[fid]
    assert any(seen == train_of[fid] for _, fid, seen in
               (((s, f, {r - 1000 for r in rows}) for s, f, rows in spies.x)))
    wheres = {w for w, _, _ in spies.y}
    assert wheres == ({"ridge_and_tuning", "univariate_screen"} if variant == "univariate"
                      else {"ridge_and_tuning", "outcome_adjustment"})
    for where, fid, values in spies.y:
        if where == "ridge_and_tuning" and variant != "univariate":
            continue                                             # adjusted residuals, not raw y
        test_y = set(np.round(y[sorted(test_of[fid])], 9))
        assert not values & test_y, (where, fid)


# --- 4. determinism (the runner checks byte identity of the written tables) -------------------------

def test_same_seed_same_result_and_different_seed_different_folds():
    X, y, _ = _signal(40, 200, seed=5)
    a = cv_ridge(_ds(X), y, config=CVRidgeConfig(seed=3, **FAST), n_permutations=9)
    b = cv_ridge(_ds(X), y, config=CVRidgeConfig(seed=3, **FAST), n_permutations=9)
    c = cv_ridge(_ds(X), y, config=CVRidgeConfig(seed=4, **FAST), n_permutations=9)
    for t in ("metrics", "summary", "folds", "null", "predictions"):
        pd.testing.assert_frame_equal(getattr(a, t), getattr(b, t), check_exact=True)
    assert np.array_equal(a.haufe_pattern, b.haufe_pattern) and a.plan.fold_seeds == b.plan.fold_seeds
    assert a.plan.fold_seeds != c.plan.fold_seeds
    assert any(not np.array_equal(ta, tc) for (_, ta), (_, tc) in zip(a.plan.outer[0], c.plan.outer[0]))


# --- 5. a family of outcomes ------------------------------------------------------------------------

def test_family_p_is_at_least_each_p_and_one_permutation_moves_every_outcome():
    X, y, _ = _signal(40, 300, seed=9, noise=1.5)
    rng = np.random.default_rng(10)
    noise = rng.standard_normal(40)
    Y = np.column_stack([y, noise, noise, rng.standard_normal(40)])     # columns 1 and 2 identical
    cfg = CVRidgeConfig(**FAST)
    res = cv_ridge(_ds(X), Y, config=cfg, n_permutations=N_PERM, outcomes=("sig", "n1", "n1b", "n2"))
    assert (res.p_perm_family >= res.p_perm).all()
    assert res.p_perm_family[1] > res.p_perm[1] or res.p_perm[1] == 1.0
    # one permutation per row of the schedule, applied to every column: identical columns get
    # identical nulls, and each column's null is the one-outcome run's null on the same schedule
    np.testing.assert_array_equal(res.r2_null[:, 1], res.r2_null[:, 2])
    for j in (0, 3):
        one = cv_ridge(_ds(X), Y[:, j], config=cfg, n_permutations=N_PERM)
        np.testing.assert_allclose(res.r2_null[:, j], one.r2_null[:, 0], rtol=1e-10, atol=1e-12)
        assert one.p_perm_family[0] == one.p_perm[0]
    fam = res.r2_null.max(axis=1)
    for j in range(4):
        assert res.p_perm_family[j] == pytest.approx((1 + np.sum(fam >= res.observed[j])) / (N_PERM + 1))
    assert list(res.null.columns) == list(NULL_COLUMNS) and len(res.null) == 4 * N_PERM


def test_a_nan_outcome_gets_nan_p_and_leaves_the_family_null_alone():
    # A constant outcome has no target variance: its observed r2_mean is NaN and so is every
    # entry of its null column. Its p values must be NaN (never the minimum p), and its NaN
    # null column must not touch the family maximum: the signal column's p_perm_family is
    # exactly that of the one-outcome run on the same schedule.
    X, y, _ = _signal(40, 200, seed=12, noise=0.8)
    Y = np.column_stack([y, np.full(40, 2.5)])
    cfg = CVRidgeConfig(**FAST)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = cv_ridge(_ds(X), Y, config=cfg, n_permutations=N_PERM, outcomes=("sig", "flat"))
    assert np.isnan(res.observed[1]) and np.isnan(res.r2_null[:, 1]).all()
    assert np.isnan(res.p_perm[1]) and np.isnan(res.p_perm_family[1])
    assert np.isnan(res.summary.loc[1, "p_perm"]) and np.isnan(res.summary.loc[1, "p_perm_family"])
    one = cv_ridge(_ds(X), y, config=cfg, n_permutations=N_PERM)
    np.testing.assert_allclose(res.r2_null[:, 0], one.r2_null[:, 0], rtol=1e-10, atol=1e-12)
    assert res.p_perm[0] == one.p_perm[0]
    assert res.p_perm_family[0] == one.p_perm_family[0] == one.p_perm[0]
    assert res.p_perm[0] == pytest.approx(1.0 / (N_PERM + 1))       # the signal is still found
    # a pure-noise outcome beside the constant one: its family p is its own p, not the minimum
    noise = np.random.default_rng(13).standard_normal(40)
    with np.errstate(divide="ignore", invalid="ignore"):
        pair = cv_ridge(_ds(X), np.column_stack([noise, np.full(40, 2.5)]), config=cfg, n_permutations=N_PERM)
    alone = cv_ridge(_ds(X), noise, config=cfg, n_permutations=N_PERM)
    assert alone.p_perm[0] > 1.0 / (N_PERM + 1)
    assert pair.p_perm_family[0] == alone.p_perm_family[0] == alone.p_perm[0]


# --- 6. the training-mean baseline ----------------------------------------------------------------

def test_predicting_the_training_mean_scores_exactly_zero():
    X, y, _ = _signal(40, 100, seed=12)
    res = cv_ridge(_ds(X), y, config=CVRidgeConfig(**FAST), n_permutations=0)
    for r in range(2):
        d = res.predictions[res.predictions["repeat"] == r]
        assert r2_oos(d["y_target"], d["y_train_mean"], d["y_train_mean"]) == 0.0
        assert r2_oos(d["y_target"], d["y_pred"], d["y_train_mean"]) == res.metrics.loc[r, "r2"]
    assert r2_oos([1.0, 2.0, 4.0], [2.5, 2.5, 3.0], [2.5, 2.5, 3.0]) == 0.0
    assert np.isnan(r2_oos([1.0, 1.0], [0.0, 0.0], [1.0, 1.0]))


# --- 7. covariates ----------------------------------------------------------------------------------

def test_a_feature_driven_only_by_a_covariate_gives_no_signal_after_in_fold_removal():
    rng = np.random.default_rng(21)
    n, p = 40, 200
    c = rng.standard_normal(n)
    X = rng.standard_normal((n, p))
    X[:, :50] += 2.0 * np.outer(c, rng.standard_normal(50))
    y = c + 0.5 * rng.standard_normal(n)
    raw = cv_ridge(_ds(X), y, config=CVRidgeConfig(**FAST), n_permutations=0)
    removed = cv_ridge(_ds(X, C=c[:, None]), y, config=CVRidgeConfig(**FAST), n_permutations=0)
    assert raw.observed[0] > 0.4
    assert removed.observed[0] <= 0.05


def test_adjust_outcome_true_and_false_answer_different_questions():
    """y = covariate + s, and the features carry s only. False predicts y as measured (the
    covariate's share is unpredictable); True predicts y minus the covariate — mostly s."""
    rng = np.random.default_rng(22)
    n, p = 40, 300
    c, s = rng.standard_normal(n), rng.standard_normal(n)
    X = 0.5 * np.outer(s, rng.standard_normal(p)) + rng.standard_normal((n, p))
    y = 1.2 * c + s + 0.3 * rng.standard_normal(n)
    ds = _ds(X, C=c[:, None])
    off = cv_ridge(ds, y, config=CVRidgeConfig(adjust_outcome=False, **FAST), n_permutations=0)
    on = cv_ridge(ds, y, config=CVRidgeConfig(adjust_outcome=True, **FAST), n_permutations=0)
    assert on.observed[0] > 0.6
    assert off.observed[0] < on.observed[0] - 0.2
    # the adjusted target is the in-fold residual: its training mean is ~0
    assert np.abs(on.predictions["y_train_mean"]).max() < 1e-12
    with pytest.raises(CVRegressionError, match="adjust_outcome=True needs covariates"):
        cv_ridge(_ds(X), y, config=CVRidgeConfig(adjust_outcome=True, **FAST), n_permutations=0)


# --- 8. grouping ------------------------------------------------------------------------------------

def test_long_format_is_refused():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.array([f"P{i:03d}" for i in range(20)], dtype=object), 2)
    with pytest.raises(CVRegressionError, match="long format"):
        cv_ridge(_ds(rng.standard_normal((40, 10)), groups=groups), rng.standard_normal(40), n_permutations=0)


def test_a_person_is_never_on_both_sides_of_a_split():
    groups = np.repeat(np.array([f"P{i:03d}" for i in range(23)], dtype=object), 3)    # long format too
    groups = groups[np.random.default_rng(1).permutation(groups.size)]
    plan = fold_plan(groups, n_splits=5, n_repeats=3, n_splits_inner=4, seed=2)
    for r in range(3):
        tests = []
        for f, (train, test) in enumerate(plan.outer[r]):
            assert not set(groups[train]) & set(groups[test])
            assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(groups.size))
            tests.append(test)
            for itr, iva in plan.inner[r][f]:
                assert not set(groups[itr]) & set(groups[iva])
                assert np.array_equal(np.sort(np.concatenate([itr, iva])), np.sort(train))
        assert np.array_equal(np.sort(np.concatenate(tests)), np.arange(groups.size))   # each row tested once
    sizes = [np.unique(groups[t]).size for _, t in plan.outer[0]]
    assert max(sizes) - min(sizes) <= 1
    a = grouped_kfold(groups, 5, np.random.default_rng(3))
    b = grouped_kfold(groups[::-1], 5, np.random.default_rng(3))      # row order does not move a person's fold
    for (_, ta), (_, tb) in zip(a, b):
        assert set(groups[ta]) == set(groups[::-1][tb])


# --- shapes, options, errors ------------------------------------------------------------------------

def test_tables_have_their_pinned_columns_and_sizes():
    X, y, _ = _signal(40, 80, seed=2)
    res = cv_ridge(_ds(X), np.column_stack([y, -y + 1]), config=CVRidgeConfig(**FAST), n_permutations=4,
                   outcomes=("a", "b"))
    assert list(res.metrics.columns) == list(METRIC_COLUMNS) and len(res.metrics) == 4
    assert list(res.summary.columns) == list(SUMMARY_COLUMNS) and list(res.summary["outcome"]) == ["a", "b"]
    assert list(res.folds.columns) == list(FOLD_COLUMNS) and len(res.folds) == 2 * 2 * 5
    assert list(res.predictions.columns) == list(PREDICTION_COLUMNS) and len(res.predictions) == 2 * 2 * 40
    assert res.mean_weight.shape == res.haufe_pattern.shape == res.selection_frequency.shape == (2, 80)
    assert res.folds["chosen_alpha"].isin(CVRidgeConfig().alpha_grid).all()
    np.testing.assert_allclose(res.folds["penalty"] / res.folds["chosen_alpha"], 80.0)   # λ = alpha · p
    np.testing.assert_allclose(res.haufe_pattern[0], -res.haufe_pattern[1], atol=1e-10)  # y ↦ 1 − y flips it
    assert res.schedule_hash is not None


def test_no_permutations_gives_nan_p():
    X, y, _ = _signal(40, 30, seed=1)
    res = cv_ridge(_ds(X), y, config=CVRidgeConfig(**FAST), n_permutations=0)
    assert np.isnan(res.p_perm).all() and res.null.empty and res.schedule_hash is None


def test_top_k_options_clip_and_order():
    opts = cvregress._top_k_options
    assert opts(CVRidgeConfig(), 500) == [None]
    assert opts(CVRidgeConfig(screening="univariate", top_k_grid=(1000, 10, None, 10)), 500) == [10, None]
    assert opts(CVRidgeConfig(screening="univariate", top_k_grid=(20, 10)), 500) == [10, 20]


@pytest.mark.parametrize("kw, match", [
    (dict(screening="lasso"), "screening must be one of"),
    (dict(alpha_grid=(1.0, -1.0)), "positive finite"),
    (dict(alpha_grid=(1.0, 1.0)), "repeats"),
    (dict(screening="univariate", top_k_grid=(0,)), "top_k_grid"),
    (dict(screening="reliability"), "half1 / half2"),
    (dict(n_splits=50), "cannot fill"),
    (dict(n_splits_inner=1), "n_splits_inner"),
])
def test_bad_config_is_refused(kw, match):
    rng = np.random.default_rng(0)
    with pytest.raises(CVRegressionError, match=match):
        cv_ridge(_ds(rng.standard_normal((40, 10))), rng.standard_normal(40), config=CVRidgeConfig(**kw),
                 n_permutations=0)


def test_bad_outcomes_are_refused():
    rng = np.random.default_rng(0)
    ds = _ds(rng.standard_normal((40, 10)))
    with pytest.raises(CVRegressionError, match="non-finite"):
        cv_ridge(ds, np.r_[np.nan, np.zeros(39)], n_permutations=0)
    with pytest.raises(CVRegressionError, match="Y must be"):
        cv_ridge(ds, np.zeros(39), n_permutations=0)
    with pytest.raises(CVRegressionError, match="outcome names"):
        cv_ridge(ds, rng.standard_normal(40), outcomes=("a", "b"), n_permutations=0)
