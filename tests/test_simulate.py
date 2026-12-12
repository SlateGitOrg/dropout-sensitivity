import numpy as np
import pytest

from dropout_sensitivity.patterns import pattern_codes, validate_monotone
from dropout_sensitivity.simulate import TRUE_EFFECT, VISITS, simulate_trial


def test_same_seed_same_trial_and_different_seed_differs():
    a, b, c = simulate_trial(7), simulate_trial(7), simulate_trial(8)
    assert a.data.equals(b.data) and a.full.equals(b.full)
    assert not a.data["baseline"].equals(c.data["baseline"])


def test_design_is_420_patients_one_to_one_within_regions(mnar_trial):
    data = mnar_trial.data
    assert len(data) == 420
    counts = data.groupby(["region", "arm"]).size()
    assert counts.tolist() == [70] * 6
    assert data["patient_id"].is_unique


def test_baseline_distribution_and_full_data_has_no_holes(mnar_trial):
    full = mnar_trial.full
    assert full[list(VISITS)].notna().all().all()
    assert full["baseline"].mean() == pytest.approx(8.2, abs=0.15)
    assert full["baseline"].std() == pytest.approx(0.8, abs=0.1)


def test_observed_values_equal_the_full_data_where_present(mnar_trial):
    for visit in VISITS:
        seen = mnar_trial.data[visit].notna()
        assert (mnar_trial.data.loc[seen, visit] == mnar_trial.full.loc[seen, visit]).all()


def test_dropout_is_monotone(mnar_trial, mar_trial):
    validate_monotone(mnar_trial.data)
    validate_monotone(mar_trial.data)
    assert set(pattern_codes(mnar_trial.data)) <= {"OOO", "OOM", "OMM", "MMM"}


def test_visit_means_and_residual_structure_in_a_large_trial():
    big = simulate_trial(11, "mar", n=6000).full
    for arm, expected in ((0, [-0.12, -0.22, -0.30]), (1, [-0.30, -0.52, -0.65])):
        means = big.loc[big["arm"] == arm, list(VISITS)].mean().to_numpy()
        assert means == pytest.approx(expected, abs=0.05)
    resid = big[list(VISITS)] - big.groupby("arm")[list(VISITS)].transform("mean")
    assert resid.std().to_numpy() == pytest.approx([0.55] * 3, abs=0.05)
    assert np.corrcoef(resid["wk4"], resid["wk8"])[0, 1] == pytest.approx(0.7, abs=0.04)
    assert np.corrcoef(resid["wk4"], resid["wk12"])[0, 1] == pytest.approx(0.49, abs=0.05)


@pytest.mark.parametrize("mechanism", ["mar", "mnar"])
def test_week_12_dropout_rates_match_the_design(mechanism):
    trials = [simulate_trial(s, mechanism) for s in range(40)]
    placebo = np.mean([t.dropout_rate(0) for t in trials])
    treatment = np.mean([t.dropout_rate(1) for t in trials])
    assert placebo == pytest.approx(0.12, abs=0.02)
    assert treatment == pytest.approx(0.22, abs=0.02)


def test_mnar_dropouts_were_poorer_responders_than_the_patients_who_stayed():
    gaps = []
    for s in range(20):
        t = simulate_trial(s, "mnar")
        treated = t.data["arm"] == 1
        left = t.data["wk12"].isna() & treated
        gaps.append(t.full.loc[left, "wk12"].mean() - t.full.loc[treated & ~left, "wk12"].mean())
    assert np.mean(gaps) > 0.2  # leavers' HbA1c change is higher, i.e. less improvement


def test_generating_effect_is_minus_035():
    assert TRUE_EFFECT == pytest.approx(-0.35)


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError, match="mechanism"):
        simulate_trial(1, "mcar")
    with pytest.raises(ValueError, match="multiple of"):
        simulate_trial(1, n=100)
