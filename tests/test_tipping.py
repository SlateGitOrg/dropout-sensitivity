import numpy as np
import pytest
from scipy.optimize import brentq

from dropout_sensitivity.mi import draw_noise, impute_monotone, mi_effect, pool_week12
from dropout_sensitivity.tipping import (
    DEFAULT_GRID,
    apply_delta,
    delta_curve,
    p_values,
    tipping_delta,
)

GRID21 = tuple(round(0.1 * i, 3) for i in range(21))


@pytest.fixture(scope="module")
def curve(mnar_trial):
    return delta_curve(mnar_trial.data, m=30, seed=4)


def test_default_grid_has_21_points_from_zero():
    assert len(DEFAULT_GRID) == 21 and DEFAULT_GRID[0] == 0


def test_delta_zero_reproduces_mar_mi(mnar_trial, curve):
    mar = mi_effect(mnar_trial.data, 30, seed=4)
    zero = curve.pooled(0.0)
    assert zero.estimate == pytest.approx(mar.estimate, abs=1e-12)
    assert zero.total == pytest.approx(mar.total, abs=1e-12)
    assert zero.p_value == pytest.approx(mar.p_value, abs=1e-12)


def test_delta_zero_leaves_the_raw_imputed_week12_values_unchanged(mnar_trial, curve):
    for imp in curve.imputations:
        assert np.array_equal(apply_delta(mnar_trial.data, imp, 0.0), imp.values[:, -1])
    raw = pool_week12(mnar_trial.data, [i.values[:, -1] for i in curve.imputations])
    assert curve.pooled(0.0).estimate == pytest.approx(raw.estimate, abs=1e-12)
    assert curve.pooled(0.0).p_value == pytest.approx(raw.p_value, abs=1e-12)


def test_delta_shifts_only_imputed_treatment_values(mnar_trial):
    data = mnar_trial.data
    imp = impute_monotone(data, draw_noise(4, 0, len(data)))
    shifted = apply_delta(data, imp, 0.8)
    moved = shifted != imp.values[:, -1]
    treated_missing = (data["arm"] == 1).to_numpy() & imp.imputed[:, -1]
    assert (moved == treated_missing).all()
    assert np.allclose(shifted[moved] - imp.values[moved, -1], 0.8, atol=1e-12)


def test_effect_moves_toward_zero_as_delta_grows(curve):
    estimates = [curve.pooled(d).estimate for d in GRID21]
    assert all(b > a for a, b in zip(estimates, estimates[1:], strict=False))


def test_p_value_is_non_decreasing_over_a_21_point_grid(curve):
    ps = p_values(curve, GRID21)
    assert len(ps) == 21
    assert all(b >= a - 1e-15 for a, b in zip(ps, ps[1:], strict=False))
    assert ps[0] < 0.05 < ps[-1]


def test_bisection_matches_the_grid_bracket_and_an_independent_root(curve):
    ps = p_values(curve, GRID21)
    hi = next(i for i, p in enumerate(ps) if p >= 0.05)
    lo_grid, hi_grid = GRID21[hi - 1], GRID21[hi]
    tip = tipping_delta(curve, GRID21)
    assert lo_grid - 0.005 <= tip <= hi_grid + 0.005
    root = brentq(lambda d: curve.p_value(d) - 0.05, lo_grid, hi_grid, xtol=1e-9)
    assert tip == pytest.approx(root, abs=0.005)


def test_tipping_delta_is_deterministic_in_the_seed(mnar_trial, curve):
    again = delta_curve(mnar_trial.data, m=30, seed=4)
    assert tipping_delta(again) == tipping_delta(curve)


def test_tipping_delta_for_seed_4_mnar_is_finite_and_plausible(mnar_trial):
    tip = tipping_delta(delta_curve(mnar_trial.data, m=50, seed=4))
    assert tip is not None and 0.4 <= tip <= 1.6


def test_no_tipping_point_when_the_result_is_never_significant_or_never_tips(curve):
    assert tipping_delta(curve, grid=(0.0, 0.1, 0.2)) is None  # still significant
    assert tipping_delta(curve, grid=(1.9, 2.0)) is None  # already non-significant at start
    assert np.isfinite(tipping_delta(curve, grid=(0.0, 2.0)))
