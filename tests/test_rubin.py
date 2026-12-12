import pytest
from scipy import stats

from dropout_sensitivity.rubin import pool


def test_rubin_hand_worked_fixture():
    pooled = pool([1.0, 1.2, 1.1], [0.04, 0.05, 0.045], 100)
    assert pooled.estimate == pytest.approx(1.1, abs=1e-3)
    assert pooled.within == pytest.approx(0.045, abs=1e-3)
    assert pooled.between == pytest.approx(0.01, abs=1e-3)
    assert pooled.total == pytest.approx(0.058333, abs=1e-3)
    assert pooled.df == pytest.approx(25.418, abs=1e-3)


def test_fraction_of_missing_information_matches_formula():
    pooled = pool([1.0, 1.2, 1.1], [0.04, 0.05, 0.045], 100)
    r = (4 / 3) * 0.01 / 0.045
    assert pooled.fmi == pytest.approx((r + 2 / (25.418 + 3)) / (r + 1), abs=1e-3)


def test_interval_and_p_value_use_the_barnard_rubin_df():
    pooled = pool([1.0, 1.2, 1.1], [0.04, 0.05, 0.045], 100)
    q = stats.t.ppf(0.975, pooled.df)
    lo, hi = pooled.ci()
    assert lo == pytest.approx(1.1 - q * pooled.total**0.5)
    assert hi == pytest.approx(1.1 + q * pooled.total**0.5)
    t_stat = 1.1 / pooled.total**0.5
    assert pooled.p_value == pytest.approx(2 * stats.t.sf(t_stat, pooled.df))


def test_zero_between_variance_gives_complete_data_inference():
    pooled = pool([0.5, 0.5, 0.5, 0.5], [0.02] * 4, 50)
    assert pooled.between == 0
    assert pooled.total == pytest.approx(0.02, abs=1e-15)
    assert pooled.fmi == pytest.approx(2 / (pooled.df + 3), abs=1e-12)
    assert pooled.df == pytest.approx(51 / 53 * 50)


def test_pooling_needs_two_imputations():
    with pytest.raises(ValueError, match="at least two"):
        pool([1.0], [0.1], 10)
