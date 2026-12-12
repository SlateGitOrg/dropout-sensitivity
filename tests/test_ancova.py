import numpy as np
import pytest

from dropout_sensitivity.ancova import design_matrix, fit_ancova, fit_ols


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    arm = np.tile([0, 1], n // 2)
    region = np.repeat([1, 2, 3], n // 3)
    baseline = rng.normal(8, 1, n)
    y = -0.3 - 0.4 * arm - 0.1 * baseline + 0.2 * (region == 2) + rng.normal(0, 0.3, n)
    return y, arm, baseline, region


def test_design_matrix_layout():
    x = design_matrix(np.array([0, 1, 1]), np.array([7.0, 8.0, 9.0]), np.array([1, 2, 3]))
    assert x.tolist() == [[1, 0, 7, 0, 0], [1, 1, 8, 1, 0], [1, 1, 9, 0, 1]]


def test_exact_linear_data_recovers_coefficients():
    _, arm, baseline, region = _data()
    y = 1.0 - 0.4 * arm + 0.5 * baseline + 0.2 * (region == 3)
    fit = fit_ancova(y, arm, baseline, region)
    assert fit.estimate == pytest.approx(-0.4, abs=1e-10)
    assert fit.df == 60 - 5


def test_standard_error_matches_an_independent_qr_computation():
    y, arm, baseline, region = _data()
    fit = fit_ancova(y, arm, baseline, region)
    x = design_matrix(arm, baseline, region)
    q, r = np.linalg.qr(x)
    beta = np.linalg.solve(r, q.T @ y)
    resid = y - x @ beta
    s2 = resid @ resid / (len(y) - x.shape[1])
    cov = s2 * np.linalg.inv(r.T @ r)
    assert fit.estimate == pytest.approx(beta[1], abs=1e-10)
    assert fit.se == pytest.approx(np.sqrt(cov[1, 1]), abs=1e-10)


def test_interval_contains_the_estimate_and_p_is_small_for_a_strong_effect():
    y, arm, baseline, region = _data()
    fit = fit_ancova(y, arm, baseline, region)
    lo, hi = fit.ci()
    assert lo < fit.estimate < hi
    assert fit.p_value < 0.01


def test_too_few_observations_is_rejected():
    with pytest.raises(ValueError, match="need more than"):
        fit_ols(np.ones((3, 3)), np.ones(3))
