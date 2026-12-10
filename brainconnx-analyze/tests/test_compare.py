"""Tests for the generic comparison core (``core.compare``)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bcx_analyze.core.compare import (
    ICC_FLOOR,
    CompareError,
    effect_agreement,
    reliability_contrast,
    reliability_side,
    set_overlap,
)


def test_identical_effects_agree_perfectly_and_overlap_fully():
    rng = np.random.default_rng(0)
    t = rng.standard_normal(500) * 2
    ag = effect_agreement(t, t.copy())
    assert ag.n == 500
    assert ag.pearson_r == pytest.approx(1.0)
    assert ag.spearman_rho == pytest.approx(1.0)
    assert ag.sign_agreement == 1.0
    mask = np.abs(t) > 2
    ov = set_overlap(mask, mask.copy())
    assert ov.jaccard == 1.0
    assert ov.n_both == ov.n_a == ov.n_b == int(mask.sum())
    assert ov.p_hypergeom < 1e-10


def test_independent_effects_agree_near_zero_and_overlap_near_expected():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(20000), rng.standard_normal(20000)
    ag = effect_agreement(a, b)
    assert abs(ag.pearson_r) < 0.03 and abs(ag.spearman_rho) < 0.03
    assert ag.sign_agreement == pytest.approx(0.5, abs=0.02)
    ov = set_overlap(a > 1, b > 1)
    assert ov.expected_both == pytest.approx(ov.n_a * ov.n_b / ov.n_universe)
    assert abs(ov.n_both - ov.expected_both) < 4 * np.sqrt(ov.expected_both)
    assert ov.p_hypergeom > 0.001
    assert ov.odds_ratio == pytest.approx(1.0, abs=0.25)


def test_hypergeometric_p_is_one_sided_fisher():
    a = np.zeros(100, bool)
    b = np.zeros(100, bool)
    a[:30] = True
    b[20:45] = True                      # 10 in common
    ov = set_overlap(a, b)
    table = [[10, 20], [15, 55]]
    assert ov.n_both == 10
    assert ov.p_hypergeom == pytest.approx(stats.fisher_exact(table, alternative="greater")[1])
    assert ov.odds_ratio == pytest.approx(stats.fisher_exact(table)[0])
    assert ov.jaccard == pytest.approx(10 / 45)


def test_empty_sets_are_not_an_error():
    ov = set_overlap(np.zeros(10, bool), np.zeros(10, bool))
    assert ov.n_both == 0 and np.isnan(ov.jaccard) and ov.p_hypergeom == 1.0


def test_non_finite_pairs_dropped_and_degenerate_correlations_nan():
    a = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    b = np.array([1.0, 2.0, 3.0, np.inf, 5.0])
    assert effect_agreement(a, b).n == 3
    flat = effect_agreement(np.ones(5), np.arange(5.0))
    assert np.isnan(flat.pearson_r) and np.isnan(flat.spearman_rho)
    assert effect_agreement([0.0, 1.0, -1.0], [5.0, 1.0, 1.0]).n_signed == 2


@pytest.mark.parametrize("call", [
    lambda: effect_agreement([], []),
    lambda: effect_agreement([1.0, 2.0], [1.0]),
    lambda: set_overlap(np.array([1, 0]), np.array([True, False])),
    lambda: set_overlap(np.ones(3, bool), np.ones(4, bool)),
    lambda: reliability_side([np.nan, np.nan]),
    lambda: reliability_contrast([0.5], [0.5], d_a=[0.2]),
])
def test_empty_misaligned_or_unusable_input_is_a_hard_error(call):
    with pytest.raises(CompareError):
        call()


def test_reliability_only_gap_observed_ratio_equals_predicted():
    rng = np.random.default_rng(2)
    icc_a = np.full(200, 0.25) + rng.uniform(-0.01, 0.01, 200)
    icc_b = np.full(300, 0.64) + rng.uniform(-0.01, 0.01, 300)
    d_true = 0.8
    rc = reliability_contrast(icc_a, icc_b, d_true * np.sqrt(icc_a), -d_true * np.sqrt(icc_b))
    assert rc.predicted_ratio == pytest.approx(np.sqrt(0.25 / 0.64), abs=0.01)
    assert rc.observed_ratio == pytest.approx(rc.predicted_ratio, abs=0.01)
    assert rc.disattenuated_ratio == pytest.approx(1.0, abs=0.01)
    assert rc.a.median_disattenuated_abs_d == pytest.approx(d_true, abs=0.01)
    assert rc.a.median_ceiling == pytest.approx(0.5, abs=0.01)


def test_floor_caps_disattenuation_and_negative_icc_has_zero_ceiling():
    side = reliability_side([-0.2, 0.01, 0.01], [0.3, 0.3, 0.3])
    assert side.median_disattenuated_abs_d == pytest.approx(0.3 / np.sqrt(ICC_FLOOR))
    assert reliability_side([-0.2]).median_ceiling == 0.0
    rc = reliability_contrast([-0.1, -0.2], [0.5, 0.6])
    assert np.isnan(rc.predicted_ratio) and np.isnan(rc.observed_ratio)
