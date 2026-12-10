"""Tests for the specification curve, its joint test and the OLS influence diagnostics (``core.regression``).

The seven tests for ``specification_curve`` / ``joint_test`` and the
leave-one-out checks for ``influence``. Synthetic arrays only.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bcx_analyze.core import regression
from bcx_analyze.core.regression import (
    RegressionError,
    Spec,
    draw_schedule,
    influence,
    joint_test,
    ols_fit,
    permutation_regression,
    schedule_fingerprint,
    specification_curve,
)


def _world(seed=0, n=40, k=3, effect=0.4):
    """Two features (the 'measures'), two outcome versions (raw, rank) and two confound sets."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, k))
    x = 0.6 * Z[:, 0] + rng.standard_normal(n)
    xs = {"raw": x, "rank": stats.rankdata(x)}
    Zs = {"full": Z, "min": Z[:, :1]}
    Y = {f: Z @ rng.standard_normal(k) + effect * x + rng.standard_normal(n) for f in ("fa", "fb")}
    return Y, xs, Zs


def _specs(Y, xs, Zs):
    """Eight specifications, interleaved so that groups sharing (x, Z) are not contiguous."""
    return [Spec(name=f"{f}.{o}.{c}", y=Y[f], x=xs[o], Z=Zs[c]) for o in xs for c in Zs for f in Y]


def _refit_t(y, x, Z, perm):
    """Explicit Freedman–Lane: reduced fit → permuted residuals → full OLS t of x (from scratch)."""
    n = y.size
    D0 = np.column_stack([np.ones(n), Z])
    fitted = D0 @ np.linalg.lstsq(D0, y, rcond=None)[0]
    ystar = fitted + (y - fitted)[perm]
    D = np.column_stack([np.ones(n), x, Z])
    beta = np.linalg.lstsq(D, ystar, rcond=None)[0]
    e = ystar - D @ beta
    se = np.sqrt(e @ e / (n - D.shape[1]) * np.linalg.inv(D.T @ D)[1, 1])
    return beta[1] / se


# --- (1) one specification = permutation_regression ------------------------------------------

def test_one_specification_equals_permutation_regression():
    Y, xs, Zs = _world(seed=1)
    sched = draw_schedule(40, 199, seed=3)
    sc = specification_curve([Spec("one", Y["fa"], xs["raw"], Zs["full"])], schedule=sched)
    ref = permutation_regression(Y["fa"][:, None], xs["raw"], Zs["full"], schedule=sched)
    row = sc.table.iloc[0]
    for col, ref_col in (("t", "t"), ("b", "b"), ("se", "se"), ("partial_r", "partial_r"), ("p_unc", "p_unc"),
                         ("p_perm", "p_perm")):
        assert row[col] == getattr(ref, ref_col)[0], col
    assert (row["n"], row["k"], row["df"]) == (40, 3, 35)
    jt = joint_test(sc, [0])
    assert jt.p_fwer[0] == ref.p_perm_fwer[0]
    np.testing.assert_array_equal(jt.nulls["max_abs_t"], ref.max_abs_t_null)
    assert sc.schedule_hash == ref.schedule_hash == schedule_fingerprint(sched) and sc.n_permutations == 199


def test_grouping_never_changes_values_and_keeps_input_order():
    """Specifications sharing (x, Z) are fitted together; each column equals its own single-spec curve."""
    Y, xs, Zs = _world(seed=2)
    specs = _specs(Y, xs, Zs)
    sched = draw_schedule(40, 99, seed=4)
    sc = specification_curve(specs, schedule=sched)
    assert list(sc.table["name"]) == [s.name for s in specs] and sc.T.shape == (99, 8)
    assert list(sc.table.columns) == ["name", "n", "k", "df", "b", "se", "t", "partial_r", "p_unc", "p_perm"]
    for j, s in enumerate(specs):
        alone = specification_curve([s], schedule=sched)
        np.testing.assert_allclose(sc.T[:, j], alone.T[:, 0], rtol=1e-12, atol=1e-12)
        assert sc.table["t"].iloc[j] == pytest.approx(alone.table["t"].iloc[0], rel=1e-12)
        assert sc.table["df"].iloc[j] == 40 - 2 - np.asarray(s.Z).shape[1]


# --- (2) explicit Freedman–Lane refits ----------------------------------------------------------

def test_explicit_freedman_lane_refits_agree_with_T():
    """An explicit Freedman–Lane refit per specification reproduces the shared-schedule T."""
    Y, xs, Zs = _world(seed=5)
    specs = _specs(Y, xs, Zs)
    sched = draw_schedule(40, 60, seed=6)
    sc = specification_curve(specs, schedule=sched)
    rng = np.random.default_rng(7)
    pairs = [(0, 0), (len(specs) - 1, sched.shape[0] - 1)] + [
        (int(rng.integers(len(specs))), int(rng.integers(sched.shape[0]))) for _ in range(10)]
    for si, pi in pairs:
        s = specs[si]
        assert abs(_refit_t(s.y, s.x, s.Z, sched[pi]) - sc.T[pi, si]) < 1e-8


# --- (3) duplicated specifications ----------------------------------------------------------------

def test_duplicated_specifications_identical_columns_and_count_floor():
    """S copies of one specification: identical T columns (to floating noise — BLAS may round the columns of
    one product differently in the last bits), so the count null takes only the values 0 and S.

    This is the count's floor: with highly correlated specifications the count's
    permutation p cannot fall below the share of permutations in which EVERY specification is
    significant, ``(1 + #{count* = S}) / (n_perm + 1)`` when the observed count is S — the joint
    test then has the power of one specification, not of S.
    """
    Y, xs, Zs = _world(seed=8, effect=1.0)
    S = 5
    sched = draw_schedule(40, 199, seed=9)
    sc = specification_curve([Spec(f"dup{i}", Y["fa"], xs["raw"], Zs["full"]) for i in range(S)],
                             schedule=sched)
    for j in range(1, S):
        np.testing.assert_allclose(sc.T[:, j], sc.T[:, 0], rtol=1e-12, atol=1e-12)
    jt = joint_test(sc, np.arange(S))
    assert set(np.unique(jt.nulls["count"])) <= {0, S}
    assert jt.count == S
    floor = (1 + int((jt.nulls["count"] == S).sum())) / 200
    assert jt.p_count == pytest.approx(floor)
    single = joint_test(sc, [0])
    assert jt.p_count == pytest.approx(single.p_count)        # the power of one specification


# --- (4) independent specifications under H0 -----------------------------------------------------

def test_independent_specifications_under_h0_count_is_binomial():
    """With S independent null specifications, #{significant} per permutation ≈ Binomial(S, α)."""
    rng = np.random.default_rng(10)
    n, S, alpha = 60, 40, 0.05
    Z = rng.standard_normal((n, 2))
    specs = [Spec(f"s{i}", rng.standard_normal(n), rng.standard_normal(n), Z) for i in range(S)]
    sc = specification_curve(specs, schedule=draw_schedule(n, 2000, seed=11))
    jt = joint_test(sc, np.arange(S), alpha=alpha)
    tcrit = jt.t_crit[None, :]
    total = ((sc.T < -tcrit) | (sc.T > tcrit)).sum(axis=1)
    assert abs(total.mean() - S * alpha) < 0.25                # E = 2; sd of the mean ≈ 0.03
    assert abs(total.var() - S * alpha * (1 - alpha)) < 0.5    # Var = 1.9
    neg, pos = (sc.T < -tcrit).sum(axis=1), (sc.T > tcrit).sum(axis=1)
    np.testing.assert_array_equal(jt.nulls["count"], np.maximum(neg, pos))


def test_median_p_roughly_uniform_under_h0():
    rng = np.random.default_rng(12)
    n, S = 30, 4
    ps = []
    for rep in range(200):
        x = rng.standard_normal(n)
        Z = rng.standard_normal((n, 1))
        specs = [Spec(f"s{i}", rng.standard_normal(n), x, Z) for i in range(S)]
        sc = specification_curve(specs, schedule=draw_schedule(n, 49, seed=rep))
        ps.append(joint_test(sc, np.arange(S)).p_median)
    ps = np.asarray(ps)
    assert ps.min() >= 1 / 50 and ps.max() <= 1.0
    assert 0.0 <= np.mean(ps <= 0.1) <= 0.2                    # nominal 0.1
    assert 0.35 <= np.mean(ps <= 0.5) <= 0.65                  # nominal 0.5


# --- (5) count 0 → p = 1; the sign / tie flag ---------------------------------------------------

def test_count_zero_gives_p_one():
    rng = np.random.default_rng(13)
    n = 30
    x, Z = rng.standard_normal(n), rng.standard_normal((n, 2))
    Q, _ = np.linalg.qr(np.column_stack([np.ones(n), x, Z]))
    ys = [rng.standard_normal(n) for _ in range(3)]
    ys = [y - Q[:, :2] @ (Q[:, :2].T @ y) for y in ys]        # orthogonal to [1, x]: t ≈ 0 for every spec
    sc = specification_curve([Spec(f"s{i}", y, x, None) for i, y in enumerate(ys)],
                             schedule=draw_schedule(n, 99, seed=1))
    jt = joint_test(sc, [0, 1, 2])
    assert jt.count == 0 and jt.n_negative == 0 and jt.n_positive == 0 and jt.count_sign == 0
    assert jt.p_count == 1.0


def test_sign_flag_dominant_direction_and_tie():
    rng = np.random.default_rng(14)
    n = 40
    x = rng.standard_normal(n)
    up = lambda: 2.0 * x + rng.standard_normal(n)              # noqa: E731
    down = lambda: -2.0 * x + rng.standard_normal(n)           # noqa: E731
    sched = draw_schedule(n, 99, seed=2)
    tie = joint_test(specification_curve([Spec("u", up(), x, None), Spec("d", down(), x, None)],
                                         schedule=sched), [0, 1])
    assert (tie.n_negative, tie.n_positive, tie.count, tie.count_sign) == (1, 1, 1, 0)
    neg = joint_test(specification_curve([Spec(f"d{i}", down(), x, None) for i in range(3)]
                                         + [Spec("u", up(), x, None)], schedule=sched), [0, 1, 2, 3])
    assert (neg.n_negative, neg.n_positive, neg.count, neg.count_sign) == (3, 1, 3, -1)
    assert neg.median_r < 0 and neg.p_count == pytest.approx(1 / 100)


# --- (6) the tie rule is core's -------------------------------------------------------------------

def test_identity_rows_reach_the_observed_within_the_tie_rule():
    """A schedule of identity rows reproduces the observed t up to floating noise: every p is 1."""
    Y, xs, Zs = _world(seed=15)
    specs = _specs(Y, xs, Zs)
    sched = np.tile(np.arange(40), (9, 1))
    sc = specification_curve(specs, schedule=sched)
    assert (sc.table["p_perm"] == 1.0).all()
    jt = joint_test(sc, np.arange(len(specs)))
    assert jt.p_median == 1.0 and (jt.p_fwer == 1.0).all()
    assert jt.p_count == 1.0


def test_curve_and_joint_read_cores_tie_constant(monkeypatch):
    """Widening core's ``_TIE_RTOL`` to 1 makes every permuted value reach: the curve and the joint test
    have no tie constant of their own."""
    Y, xs, Zs = _world(seed=16, effect=1.0)
    specs = _specs(Y, xs, Zs)
    sched = draw_schedule(40, 49, seed=5)
    before = joint_test(specification_curve(specs, schedule=sched), np.arange(4))
    assert before.p_median < 1.0
    monkeypatch.setattr(regression, "_TIE_RTOL", 1.0)
    sc = specification_curve(specs, schedule=sched)
    jt = joint_test(sc, np.arange(4))
    assert (sc.table["p_perm"] == 1.0).all() and jt.p_median == 1.0 and (jt.p_fwer == 1.0).all()


# --- (7) a degenerate specification raises --------------------------------------------------------

def test_degenerate_specification_raises():
    Y, xs, Zs = _world(seed=17)
    sched = draw_schedule(40, 19, seed=1)
    good = Spec("good", Y["fa"], xs["raw"], Zs["full"])
    in_span = Spec("in_span", Zs["full"] @ np.array([1.0, -2.0, 0.5]), xs["raw"], Zs["full"])
    with pytest.raises(RegressionError, match="not finite.*in_span"):
        specification_curve([good, in_span], schedule=sched)
    with pytest.raises(RegressionError, match="constant"):
        specification_curve([Spec("flat", np.full(40, 3.0), xs["raw"], Zs["full"])], schedule=sched)


def test_input_validation():
    Y, xs, Zs = _world(seed=18)
    sched = draw_schedule(40, 19, seed=1)
    with pytest.raises(RegressionError, match="at least one specification"):
        specification_curve([], schedule=sched)
    with pytest.raises(RegressionError, match="length n=40"):
        specification_curve([Spec("a", Y["fa"], xs["raw"], None), Spec("b", Y["fa"][:30], xs["raw"][:30], None)],
                            schedule=sched)
    with pytest.raises(RegressionError, match="schedule"):
        specification_curve([Spec("a", Y["fa"], xs["raw"], None)], schedule=draw_schedule(30, 9, seed=1))
    sc = specification_curve([Spec("a", Y["fa"], xs["raw"], None), Spec("b", Y["fb"], xs["raw"], None)],
                             schedule=sched)
    with pytest.raises(RegressionError, match="repeats"):
        joint_test(sc, [0, 0])
    with pytest.raises(RegressionError, match="outside"):
        joint_test(sc, [2])
    with pytest.raises(RegressionError, match="at least one"):
        joint_test(sc, [])
    with pytest.raises(RegressionError, match="alpha"):
        joint_test(sc, [0], alpha=1.5)


# --- influence ------------------------------------------------------------------------------------

def _loo_reference(y, x, Z):
    """Cook's D and DFBETAS of x from n explicit leave-one-out refits (the textbook definitions)."""
    n = y.size
    D = np.column_stack([np.ones(n), x, Z])
    p = D.shape[1]
    beta = np.linalg.lstsq(D, y, rcond=None)[0]
    e = y - D @ beta
    s2 = e @ e / (n - p)
    xx = np.linalg.inv(D.T @ D)[1, 1]
    cooks, dfb = np.empty(n), np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        b_i = np.linalg.lstsq(D[keep], y[keep], rcond=None)[0]
        e_i = y[keep] - D[keep] @ b_i
        cooks[i] = np.sum((D @ beta - D @ b_i) ** 2) / (p * s2)
        dfb[i] = (beta[1] - b_i[1]) / np.sqrt(e_i @ e_i / (n - p - 1) * xx)
    h = np.einsum("ij,ij->i", D @ np.linalg.inv(D.T @ D), D)
    return cooks, dfb, h


def test_influence_matches_explicit_leave_one_out():
    rng = np.random.default_rng(19)
    n = 25
    Z = rng.standard_normal((n, 2))
    x = rng.standard_normal(n)
    y = 0.5 * x + Z @ np.array([0.3, -0.2]) + rng.standard_normal(n)
    x[3], y[3] = 4.0, -3.0                                     # one high-leverage, influential row
    cooks, dfb, h = _loo_reference(y, x, Z)
    inf = influence(y, x, Z)
    imax, jmax = int(np.argmax(cooks)), int(np.argmax(np.abs(dfb)))
    assert imax == 3
    assert (inf.n, inf.k, inf.p_params) == (n, 2, 4)
    assert inf.max_cooks_d == pytest.approx(cooks[imax], rel=1e-9)
    assert inf.n_cooks_gt_threshold == int((cooks > 4 / n).sum()) and inf.cooks_threshold == 4 / n
    assert inf.leverage_of_max_d == pytest.approx(h[imax], rel=1e-9)
    assert inf.max_abs_dfbetas == pytest.approx(abs(dfb[jmax]), rel=1e-9)
    assert inf.dfbetas_at_max == pytest.approx(dfb[jmax], rel=1e-9)
    assert inf.dfbetas_of_max_d_subject == pytest.approx(dfb[imax], rel=1e-9)
    assert inf.n_dfbetas_gt_threshold == int((np.abs(dfb) > 2 / np.sqrt(n)).sum())
    assert inf.same_subject == (imax == jmax)


def test_influence_max_d_refit():
    rng = np.random.default_rng(20)
    n = 30
    Z = rng.standard_normal((n, 3))
    x = rng.standard_normal(n)
    y = 0.4 * x + rng.standard_normal(n)
    y[7] += 6.0 * np.sign(x[7])
    cooks, _, _ = _loo_reference(y, x, Z)
    i = int(np.argmax(cooks))
    keep = np.arange(n) != i
    full, loo = ols_fit(y[:, None], x, Z), ols_fit(y[keep][:, None], x[keep], Z[keep])
    inf = influence(y, x, Z)
    assert inf.partial_r == full.partial_r[0]
    assert (inf.loo_n, inf.loo_df) == (n - 1, n - 1 - 2 - 3)
    assert inf.loo_partial_r == loo.partial_r[0] and inf.loo_t == loo.t[0] and inf.loo_p == loo.p_unc[0]
    assert inf.loo_change == pytest.approx(loo.partial_r[0] - full.partial_r[0])


def test_influence_without_confounds_and_errors():
    rng = np.random.default_rng(21)
    n = 20
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    cooks, dfb, _ = _loo_reference(y, x, np.zeros((n, 0)))
    inf = influence(y, x)
    assert inf.k == 0 and inf.max_cooks_d == pytest.approx(cooks.max(), rel=1e-9)
    Z = np.zeros((n, 1))
    Z[0, 0] = 1.0                                              # row 0 gets its own parameter: leverage 1
    with pytest.raises(RegressionError, match="leverage 1"):
        influence(y, x, Z)
    with pytest.raises(RegressionError, match="non-finite"):
        influence(np.where(np.arange(n) == 2, np.nan, y), x)
