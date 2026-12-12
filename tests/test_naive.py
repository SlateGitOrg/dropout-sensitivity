import numpy as np
import pandas as pd
import pytest

from dropout_sensitivity.naive import completers_effect, locf_effect, locf_values

NAN = np.nan
COLS = ["patient_id", "arm", "region", "baseline", "wk4", "wk8", "wk12"]
FIVE = pd.DataFrame(
    [
        ["A1", 0, 1, 7.5, -0.1, -0.2, -0.4],
        ["A2", 0, 1, 8.5, -0.2, NAN, NAN],
        ["A3", 1, 1, 8.0, -0.3, -0.5, -0.6],
        ["A4", 1, 1, 9.0, -0.4, -0.7, NAN],
        ["A5", 1, 1, 7.0, NAN, NAN, NAN],
    ],
    columns=COLS,
)


def test_locf_carries_the_last_observed_change_and_baseline_zero():
    assert locf_values(FIVE).tolist() == [-0.4, -0.2, -0.6, -0.7, 0.0]


def test_hand_computed_arm_means_after_locf():
    values = locf_values(FIVE)
    placebo = values[FIVE["arm"].to_numpy() == 0].mean()
    treatment = values[FIVE["arm"].to_numpy() == 1].mean()
    assert placebo == pytest.approx(-0.3)
    assert treatment == pytest.approx(-1.3 / 3)
    assert treatment - placebo == pytest.approx(-0.13333333, abs=1e-7)


def test_locf_ancova_matches_normal_equations():
    x = np.column_stack(
        [np.ones(5), FIVE["arm"], FIVE["baseline"]],
    )
    y = locf_values(FIVE)
    expected = np.linalg.solve(x.T @ x, x.T @ y)[1]
    fit = locf_effect(FIVE)
    assert fit.estimate == pytest.approx(expected, abs=1e-10)
    assert fit.df == 2


def test_completers_use_only_patients_with_week_12():
    extra = pd.DataFrame(
        [
            ["A6", 0, 1, 8.2, -0.1, -0.3, -0.35],
            ["A7", 1, 1, 8.7, -0.3, -0.6, -0.8],
            ["A8", 0, 1, 7.8, -0.2, -0.2, -0.2],
        ],
        columns=COLS,
    )
    data = pd.concat([FIVE, extra], ignore_index=True)
    done = data[data["wk12"].notna()]
    assert len(done) == 5
    x = np.column_stack([np.ones(5), done["arm"], done["baseline"]])
    expected = np.linalg.solve(x.T @ x, x.T @ done["wk12"].to_numpy())[1]
    fit = completers_effect(data)
    assert fit.estimate == pytest.approx(expected, abs=1e-10)
    assert fit.df == 2
