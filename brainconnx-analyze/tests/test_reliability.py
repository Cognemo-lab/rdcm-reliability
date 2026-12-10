"""Tests for split-half reliability (core), synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from bcx_analyze.core import (
    disattenuation_ceiling,
    per_condition_reliability,
    reliability_per_feature,
)
from bcx_analyze.core.reliability import ReliabilityError


def test_identical_halves_icc_one(make_paired):
    rng = np.random.default_rng(0)
    h = rng.standard_normal((40, 8))
    icc = reliability_per_feature(h, h.copy(), "icc_c")
    np.testing.assert_allclose(icc, 1.0, atol=1e-10)
    np.testing.assert_allclose(disattenuation_ceiling(icc), 1.0, atol=1e-10)


def test_independent_halves_icc_near_zero():
    # raw ICC ~ 0; Spearman-Brown (2*raw/(1+raw)) roughly doubles it near zero, so
    # a large n is needed to keep the estimator's sampling spread small.
    rng = np.random.default_rng(1)
    n, p = 4000, 6
    h1 = rng.standard_normal((n, p))
    h2 = rng.standard_normal((n, p))
    icc = reliability_per_feature(h1, h2, "icc_c")
    assert np.all(np.abs(icc) < 0.1)


def _icc31_raw(h1, h2):
    """Independent reference: raw two-way consistency ICC(3,1), columnwise (icc31)."""
    n, k = h1.shape[0], 2
    sm = 0.5 * (h1 + h2)
    gm = sm.mean(0)
    ss_b = k * ((sm - gm) ** 2).sum(0)
    ss_w = ((h1 - sm) ** 2).sum(0) + ((h2 - sm) ** 2).sum(0)
    ss_r = n * ((h1.mean(0) - gm) ** 2 + (h2.mean(0) - gm) ** 2)
    ss_e = ss_w - ss_r
    ms_b, ms_e = ss_b / (n - 1), ss_e / (n - 1)
    return (ms_b - ms_e) / (ms_b + ms_e)


def test_spearman_brown_step_up_on_raw():
    # ICC_c must be the SB step-up of raw ICC(3,1): 2*raw/(1+raw) (pipeline 1 icc_sb).
    rng = np.random.default_rng(21)
    truth = rng.standard_normal((300, 6))
    h1 = truth + rng.standard_normal((300, 6)) * 0.7
    h2 = truth + rng.standard_normal((300, 6)) * 0.7
    raw = _icc31_raw(h1, h2)
    icc_c = reliability_per_feature(h1, h2, "icc_c")
    np.testing.assert_allclose(icc_c, 2 * raw / (1 + raw), rtol=1e-10)


def test_partial_reliability_recovered():
    # Single-half reliability ~0.5 (var_subj=1, var_noise=1); Spearman-Brown steps
    # it up to the full two-half reliability 2*0.5/(1+0.5) = 0.667.
    rng = np.random.default_rng(2)
    n, p = 1500, 5
    truth = rng.standard_normal((n, p))
    noise_sd = 1.0
    h1 = truth + rng.standard_normal((n, p)) * noise_sd
    h2 = truth + rng.standard_normal((n, p)) * noise_sd
    icc = reliability_per_feature(h1, h2, "icc_c")
    assert np.all(np.abs(icc - (2 / 3)) < 0.1)


def test_sem_zero_for_identical_and_positive_otherwise():
    rng = np.random.default_rng(3)
    h = rng.standard_normal((30, 4))
    assert np.allclose(reliability_per_feature(h, h.copy(), "sem"), 0.0)
    sem = reliability_per_feature(h, h + rng.standard_normal((30, 4)), "sem")
    assert np.all(sem > 0)


def test_nan_rows_dropped():
    rng = np.random.default_rng(4)
    h1 = rng.standard_normal((20, 5))
    h2 = h1.copy()
    h1[0] = np.nan  # subject without a usable split half
    h2[3] = np.nan
    icc = reliability_per_feature(h1, h2, "icc_c")
    assert np.all(np.isfinite(icc))
    np.testing.assert_allclose(icc, 1.0, atol=1e-10)  # remaining rows identical


def test_too_few_rows_returns_nan():
    h = np.array([[1.0, 2.0]])
    icc = reliability_per_feature(h, h.copy(), "icc_c")
    assert icc.shape == (2,) and np.all(np.isnan(icc))


def test_bad_criterion_raises():
    h = np.zeros((5, 2))
    with pytest.raises(ReliabilityError, match="criterion"):
        reliability_per_feature(h, h, "pearson")


def test_per_condition_reliability_table(make_paired):
    ds = make_paired(n_subj=60, n_feat=8, with_aux=True, half_noise=0.3, seed=8)
    table = per_condition_reliability(ds, "icc_c")
    assert list(table.index) == ds.feature_ids
    assert "reliability_icc_c" in table.columns
    assert "disattenuation_ceiling" in table.columns
    # ceiling = sqrt(max(rel, 0))
    rel = table["reliability_icc_c"].to_numpy()
    np.testing.assert_allclose(
        table["disattenuation_ceiling"].to_numpy(),
        np.sqrt(np.clip(rel, 0, None)),
        rtol=1e-10,
    )


def test_per_condition_reliability_averages_two_conditions(make_paired):
    ds = make_paired(n_subj=50, n_feat=6, with_aux=True, half_noise=0.2, seed=10)
    table = per_condition_reliability(ds, "icc_c")
    h1, h2, y = ds.aux["half1"], ds.aux["half2"], ds.y
    manual = np.nanmean(np.vstack([
        reliability_per_feature(h1[y == 0], h2[y == 0], "icc_c"),
        reliability_per_feature(h1[y == 1], h2[y == 1], "icc_c"),
    ]), axis=0)
    np.testing.assert_allclose(table["reliability_icc_c"].to_numpy(), manual, rtol=1e-10)


def test_per_condition_reliability_needs_aux(make_paired):
    ds = make_paired(n_subj=10, n_feat=4, with_aux=False, seed=0)
    with pytest.raises(ReliabilityError, match="aux"):
        per_condition_reliability(ds, "icc_c")
