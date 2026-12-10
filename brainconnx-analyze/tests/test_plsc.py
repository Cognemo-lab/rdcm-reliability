"""Core PLS correlation (``bcx_analyze.core.plsc``): task + behavioural modes."""

from __future__ import annotations

import numpy as np
import pytest

from bcx_analyze.core.plsc import (
    PlscError,
    align_to_reference,
    behavioural_pls,
    bootstrap_rows,
    permute_conditions,
    subject_design,
    task_pls,
)


def _paired(n=16, P=40, effect=1.0, k=5, noise=0.5, seed=0):
    """Paired 2-condition data: condition 1 = condition 0 + ``effect`` on the first ``k`` features."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, P))
    eff = np.zeros(P)
    eff[:k] = effect
    X = np.vstack([base + noise * rng.standard_normal((n, P)),
                   base + eff + noise * rng.standard_normal((n, P))])
    y = np.r_[np.zeros(n, int), np.ones(n, int)]
    subj = np.r_[np.arange(n), np.arange(n)]
    return X, y, subj


def _corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


# --- task mode -------------------------------------------------------------------------

def test_two_conditions_give_one_lv_proportional_to_mean_difference():
    X, y, subj = _paired()
    r = task_pls(X, y, subj, n_perm=0, n_boot=0)
    assert r.n_lvs == 1                                     # the zero-s LV is dropped
    d = X[y == 1].mean(0) - X[y == 0].mean(0)
    np.testing.assert_allclose(r.brain_saliences[:, 0], d / np.linalg.norm(d), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(r.brain_saliences, axis=0), 1.0)
    np.testing.assert_allclose(r.pct_covariance, [100.0])
    assert r.design == "paired"


def test_offset_data_still_gives_one_lv():
    # EC self-connections sit at ≈ −0.5 with ~1e-3 spread: the zero-s LV must not survive
    # floating-point cancellation (raw ec_self once returned 2 LVs).
    rng = np.random.default_rng(0)
    n, P = 45, 132
    base = -0.5 + 1e-3 * rng.standard_normal((n, P))
    X = np.vstack([base + 1e-4 * rng.standard_normal((n, P)),
                   base + 2e-5 + 1e-4 * rng.standard_normal((n, P))])
    y = np.r_[np.zeros(n, int), np.ones(n, int)]
    subj = np.r_[np.arange(n), np.arange(n)]
    for k in range(10):
        r = task_pls(X + k * 1e-7, y, subj, n_perm=5, n_boot=5, seed=k)
        assert r.n_lvs == 1
        d = X[n:].mean(0) - X[:n].mean(0)
        assert _corr(r.brain_saliences[:, 0], d) > 1 - 1e-9


def test_planted_task_pattern_recovered_and_significant():
    X, y, subj = _paired(effect=1.5, k=5, seed=3)
    r = task_pls(X, y, subj, n_perm=199, n_boot=199, seed=1)
    top = np.argsort(-np.abs(r.bsr[:, 0]))[:5]
    assert set(top) == set(range(5))
    assert (r.bsr[:5, 0] > 0).all()                         # higher in condition 1 → positive
    assert r.p_perm[0] == pytest.approx(1 / 200)            # the add-one floor, never 0


def test_task_bsr_tracks_paired_t():
    X, y, subj = _paired(n=20, P=60, effect=0.6, k=20, seed=5)
    r = task_pls(X, y, subj, n_perm=0, n_boot=500, seed=0)
    D = X[y == 1] - X[y == 0]
    t = D.mean(0) / (D.std(0, ddof=1) / np.sqrt(D.shape[0]))
    assert _corr(r.bsr[:, 0], t) > 0.95


def test_scores_and_design_scores():
    X, y, subj = _paired(seed=2)
    r = task_pls(X, y, subj, n_perm=0, n_boot=0)
    np.testing.assert_allclose(r.brain_scores, X @ r.brain_saliences)
    means = np.vstack([r.brain_scores[y == c].mean(0) for c in (0, 1)])
    np.testing.assert_allclose(r.design_scores, means - means.mean(0), atol=1e-12)
    np.testing.assert_allclose(r.design_scores, r.design_saliences * r.singular_values, atol=1e-12)
    assert r.design_scores[1, 0] > 0 > r.design_scores[0, 0]
    assert r.design_scores[1, 0] == pytest.approx(-r.design_scores[0, 0])


def test_sign_and_seed_determinism():
    X, y, subj = _paired(seed=4)
    a = task_pls(X, y, subj, n_perm=50, n_boot=50, seed=7)
    b = task_pls(X, y, subj, n_perm=50, n_boot=50, seed=7)
    np.testing.assert_array_equal(a.bsr, b.bsr)
    np.testing.assert_array_equal(a.null_singular_values, b.null_singular_values)
    np.testing.assert_array_equal(a.ci_lo, b.ci_lo)
    assert a.design_saliences[-1, 0] > 0                    # last condition positive
    # relabelling the conditions flips V: still "last condition positive"
    flipped = task_pls(X, 1 - y, subj, n_perm=0, n_boot=0)
    np.testing.assert_allclose(flipped.brain_saliences, -a.brain_saliences, atol=1e-12)


def test_perm_count_does_not_change_bootstrap():
    X, y, subj = _paired(seed=4)
    a = task_pls(X, y, subj, n_perm=10, n_boot=40, seed=3)
    b = task_pls(X, y, subj, n_perm=90, n_boot=40, seed=3)
    np.testing.assert_array_equal(a.bsr, b.bsr)


def test_null_data_p_not_small_and_never_below_floor():
    ps = []
    for seed in range(20):
        X, y, subj = _paired(n=12, P=30, effect=0.0, seed=100 + seed)
        r = task_pls(X, y, subj, n_perm=199, n_boot=0, seed=seed)
        ps.append(r.p_perm[0])
    ps = np.array(ps)
    assert ps.min() >= 1 / 200
    assert (ps < 0.05).sum() <= 4                            # ~1 expected by chance
    assert np.median(ps) > 0.2


def test_three_conditions_two_lvs_and_ci_covers_observed():
    rng = np.random.default_rng(0)
    n, P = 15, 30
    base = rng.standard_normal((n, P))
    shifts = [np.zeros(P), np.r_[np.ones(5), np.zeros(P - 5)], np.r_[np.zeros(5), np.ones(5), np.zeros(P - 10)]]
    X = np.vstack([base + s + 0.4 * rng.standard_normal((n, P)) for s in shifts])
    y = np.repeat([0, 1, 2], n)
    subj = np.tile(np.arange(n), 3)
    r = task_pls(X, y, subj, n_perm=99, n_boot=199, seed=0)
    assert r.n_lvs == 2
    assert r.pct_covariance.sum() == pytest.approx(100.0)
    assert (r.ci_lo <= r.design_scores + 1e-12).all() and (r.design_scores <= r.ci_hi + 1e-12).all()
    assert r.null_singular_values.shape == (99, 2)


def test_unpaired_task_design():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((30, 20))
    X[15:, :3] += 2.0
    y = np.r_[np.zeros(15, int), np.ones(15, int)]
    r = task_pls(X, y, np.arange(30), n_perm=99, n_boot=99, seed=0)
    assert r.design == "unpaired"
    assert set(np.argsort(-np.abs(r.bsr[:, 0]))[:3]) == {0, 1, 2}


# --- resampling building blocks -----------------------------------------------------------

def test_paired_permutation_never_mixes_subjects():
    subj = np.r_[np.arange(10), np.arange(10)]
    y = np.r_[np.zeros(10, int), np.ones(10, int)]
    rng = np.random.default_rng(0)
    swapped = 0
    for _ in range(200):
        yp = permute_conditions(y, subj, rng)
        for s in range(10):
            assert sorted(yp[subj == s]) == [0, 1]
        swapped += int((yp != y).any())
    assert swapped > 150                                    # it does relabel


def test_unpaired_permutation_preserves_class_sizes():
    y = np.r_[np.zeros(7, int), np.ones(5, int)]
    rng = np.random.default_rng(0)
    yp = permute_conditions(y, np.arange(12), rng)
    assert np.bincount(yp).tolist() == [7, 5]


def test_bootstrap_keeps_pairs():
    subj = np.r_[np.arange(10), np.arange(10)]
    y = np.r_[np.zeros(10, int), np.ones(10, int)]
    rng = np.random.default_rng(0)
    for _ in range(50):
        rows = bootstrap_rows(subj, y, "paired", rng)
        assert rows.size == 20
        for s in np.unique(subj[rows]):
            drawn = rows[subj[rows] == s]
            assert (y[drawn] == 0).sum() == (y[drawn] == 1).sum()   # both rows travel together


def test_unpaired_bootstrap_resamples_within_condition():
    y = np.r_[np.zeros(6, int), np.ones(4, int)]
    rows = bootstrap_rows(np.arange(10), y, "unpaired", np.random.default_rng(0))
    assert np.bincount(y[rows]).tolist() == [6, 4]


def test_procrustes_flips_a_sign_flipped_resample_back():
    rng = np.random.default_rng(0)
    U = np.array([[-0.7071], [0.7071]])
    VS = rng.standard_normal((25, 1))
    np.testing.assert_allclose(align_to_reference(U, -U, -VS), VS)
    np.testing.assert_allclose(align_to_reference(U, U, VS), VS)


def test_subject_design_detection():
    assert subject_design([0, 1, 0, 1], [0, 0, 1, 1], 2) == "paired"
    assert subject_design([0, 1, 2, 3], [0, 0, 1, 1], 2) == "unpaired"
    with pytest.raises(PlscError, match="mixes"):
        subject_design([0, 1, 0, 2], [0, 0, 1, 1], 2)


# --- behavioural mode ------------------------------------------------------------------------

def test_one_y_saliences_proportional_to_correlation_vector():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 12))
    y = X[:, 0] - X[:, 1] + rng.standard_normal(30)
    r = behavioural_pls(X, y, np.arange(30), n_perm=0, n_boot=0)
    rvec = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(12)])
    assert r.n_lvs == 1
    np.testing.assert_allclose(r.brain_saliences[:, 0], rvec / np.linalg.norm(rvec), atol=1e-10)
    assert r.singular_values[0] == pytest.approx(np.linalg.norm(rvec))
    assert r.design_saliences[0, 0] > 0


def test_lv_corr_equals_corr_of_brain_score_with_y():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((25, 10))
    Y = np.c_[X[:, 2] + rng.standard_normal(25), rng.standard_normal(25)]
    r = behavioural_pls(X, Y, np.arange(25), y_columns=["a", "b"], n_perm=0, n_boot=0)
    for j in range(r.n_lvs):
        for q in range(2):
            assert r.lv_corr[q, j] == pytest.approx(_corr(r.brain_scores[:, j], Y[:, q]))
    np.testing.assert_allclose(r.brain_scores, X @ r.brain_saliences)
    assert r.y_columns == ["a", "b"]


def test_planted_behaviour_pattern_recovered():
    rng = np.random.default_rng(2)
    n, P = 60, 40
    y = rng.standard_normal(n)
    X = rng.standard_normal((n, P))
    X[:, :4] += 1.2 * y[:, None]
    r = behavioural_pls(X, y, np.arange(n), n_perm=199, n_boot=199, seed=0)
    assert set(np.argsort(-np.abs(r.bsr[:, 0]))[:4]) == {0, 1, 2, 3}
    assert r.p_perm[0] < 0.01
    assert r.ci_lo[0, 0] > 0


def test_behavioural_strata_stacked_and_sign_rule():
    rng = np.random.default_rng(3)
    n = 20
    X = rng.standard_normal((2 * n, 15))
    Y = np.c_[X[:, 0] + rng.standard_normal(2 * n), rng.standard_normal(2 * n)]
    strata = np.repeat(["A", "B"], n)
    r = behavioural_pls(X, Y, np.arange(2 * n), strata, n_perm=20, n_boot=20, seed=0)
    assert r.design_saliences.shape[0] == 4                 # 2 strata × 2 Y columns
    assert r.levels == ["A", "B"]
    assert (r.design_saliences.sum(axis=0) > 0).all()
    assert r.lv_corr.shape == (4, r.n_lvs)


# --- degenerate input ------------------------------------------------------------------------

def test_degenerate_inputs_raise():
    X, y, subj = _paired(n=6, P=5)
    with pytest.raises(PlscError, match="constant"):
        task_pls(np.ones_like(X), y, subj, n_perm=0, n_boot=0)
    Xn = X.copy()
    Xn[0, 0] = np.nan
    with pytest.raises(PlscError, match="non-finite"):
        task_pls(Xn, y, subj, n_perm=0, n_boot=0)
    with pytest.raises(PlscError, match="fewer than 2 rows"):
        task_pls(X[:7], np.r_[np.zeros(6, int), 1], np.r_[np.arange(6), 0], n_perm=0, n_boot=0)
    with pytest.raises(PlscError, match="zero"):
        task_pls(np.vstack([X[:6], X[:6]]), y, subj, n_perm=0, n_boot=0)   # identical conditions
    with pytest.raises(PlscError, match="constant within stratum"):
        behavioural_pls(X, np.ones(12), np.arange(12), n_perm=0, n_boot=0)
    with pytest.raises(PlscError, match="non-finite"):
        behavioural_pls(X, np.r_[np.nan, np.arange(11.0)], np.arange(12), n_perm=0, n_boot=0)
