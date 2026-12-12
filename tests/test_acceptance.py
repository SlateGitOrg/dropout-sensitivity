"""Statistical properties of the whole pipeline against the generator's known truth."""

import pytest

from dropout_sensitivity.ancova import fit_ancova
from dropout_sensitivity.evaluate import coverage, mean_bias
from dropout_sensitivity.mi import mi_effect
from dropout_sensitivity.simulate import TRUE_EFFECT, simulate_trial

from .conftest import cached_study


def test_mar_seed_4_mi_recovers_the_effect_and_its_interval_covers_it(mar_trial):
    pooled = mi_effect(mar_trial.data, 50, seed=4)
    lo, hi = pooled.ci()
    assert abs(pooled.estimate - TRUE_EFFECT) <= 0.12
    assert lo <= TRUE_EFFECT <= hi


def test_mar_coverage_over_100_replicates_is_nominal():
    study = cached_study(100, 20, "mar", 2000, False)
    assert 0.88 <= coverage(study) <= 0.99
    assert abs(mean_bias(study, "mar_mi")) < 0.02


def test_mnar_completers_are_optimistic_and_mar_mi_sits_between():
    study = cached_study(20, 20, "mnar", 3000, True)
    avg = study.mean()
    assert avg["full_data"] - avg["completers"] >= 0.05
    assert avg["completers"] < avg["mar_mi"] < avg["full_data"]


def test_j2r_is_less_favourable_than_mar_mi_in_at_least_19_of_20():
    study = cached_study(20, 20, "mnar", 3000, True)
    assert (study["j2r"] > study["mar_mi"]).sum() >= 19


def test_mar_mi_stays_close_to_the_full_data_effect_of_the_same_trial():
    trial = simulate_trial(4, "mar")
    full = trial.full
    full_fit = fit_ancova(
        full["wk12"].to_numpy(),
        full["arm"].to_numpy(),
        full["baseline"].to_numpy(),
        full["region"].to_numpy(),
    )
    assert abs(mi_effect(trial.data, 30, seed=4).estimate - full_fit.estimate) < 0.1


@pytest.mark.parametrize("column", ["locf", "j2r"])
def test_naive_and_conservative_methods_are_less_favourable_than_completers(column):
    study = cached_study(20, 20, "mnar", 3000, True)
    assert study[column].mean() > study["completers"].mean()
