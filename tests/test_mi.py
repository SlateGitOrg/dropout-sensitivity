import numpy as np
import pytest

from dropout_sensitivity.ancova import fit_ancova
from dropout_sensitivity.mi import (
    draw_noise,
    impute_monotone,
    mi_effect,
    posterior_sigma2,
)
from dropout_sensitivity.reference import impute_j2r, j2r_effect
from dropout_sensitivity.simulate import VISITS


def test_posterior_sigma2_mean_matches_theory():
    s2, df = 0.30, 30
    u = np.random.default_rng(5).random(5000)
    draws = posterior_sigma2(s2, df, u)
    assert draws.mean() == pytest.approx(s2 * df / (df - 2), rel=0.02)
    assert (draws > 0).all()


def test_no_missing_data_reduces_to_the_complete_data_ancova(mnar_trial):
    full = mnar_trial.full
    pooled = mi_effect(full, m=5, seed=1)
    fit = fit_ancova(
        full["wk12"].to_numpy(),
        full["arm"].to_numpy(),
        full["baseline"].to_numpy(),
        full["region"].to_numpy(),
    )
    assert pooled.estimate == pytest.approx(fit.estimate, abs=1e-12)
    assert pooled.se == pytest.approx(fit.se, abs=1e-12)
    assert pooled.between < 1e-20


def test_imputation_keeps_observed_values_and_fills_every_hole(mnar_trial):
    data = mnar_trial.data
    imp = impute_monotone(data, draw_noise(1, 0, len(data)))
    observed = data[list(VISITS)].to_numpy()
    assert not np.isnan(imp.values).any()
    assert (imp.imputed == np.isnan(observed)).all()
    assert (imp.values[~imp.imputed] == observed[~imp.imputed]).all()


def test_imputation_is_deterministic_given_the_seed(mnar_trial):
    data = mnar_trial.data
    a = impute_monotone(data, draw_noise(3, 2, len(data))).values
    b = impute_monotone(data, draw_noise(3, 2, len(data))).values
    c = impute_monotone(data, draw_noise(3, 3, len(data))).values
    assert (a == b).all() and not (a == c).all()


def test_between_imputation_variance_is_positive_with_missing_data(mnar_trial):
    pooled = mi_effect(mnar_trial.data, m=20, seed=4)
    assert pooled.between > 0
    assert 0.02 < pooled.fmi < 0.5
    assert pooled.df > 20


def test_j2r_changes_only_the_treatment_dropouts(mnar_trial):
    data = mnar_trial.data
    noise = draw_noise(4, 0, len(data))
    mar = impute_monotone(data, noise)
    j2r = impute_j2r(data, noise)
    placebo = (data["arm"] == 0).to_numpy()
    assert (mar.values[placebo] == j2r.values[placebo]).all()
    treated_missing = mar.imputed & ~placebo[:, None]
    assert (mar.values[treated_missing] != j2r.values[treated_missing]).all()


def test_j2r_is_less_favourable_than_mar_mi(mnar_trial):
    mar = mi_effect(mnar_trial.data, 30, seed=4)
    j2r = j2r_effect(mnar_trial.data, 30, seed=4)
    assert j2r.estimate > mar.estimate


def test_j2r_dropouts_are_imputed_toward_the_placebo_mean(mnar_trial):
    data = mnar_trial.data
    imps = [impute_j2r(data, draw_noise(9, i, len(data))) for i in range(40)]
    treated_gone = ((data["arm"] == 1) & data["wk12"].isna()).to_numpy()
    placebo_wk12 = data.loc[data["arm"] == 0, "wk12"].mean()
    treated_wk12 = data.loc[(data["arm"] == 1) & data["wk12"].notna(), "wk12"].mean()
    imputed = np.mean([imp.values[treated_gone, 2].mean() for imp in imps])
    assert abs(imputed - placebo_wk12) < abs(imputed - treated_wk12)
