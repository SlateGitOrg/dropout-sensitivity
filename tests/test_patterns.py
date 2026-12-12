import numpy as np
import pandas as pd
import pytest

from dropout_sensitivity.patterns import (
    is_monotone,
    missing_pattern_table,
    pattern_codes,
    validate_monotone,
)


def _frame(rows):
    cols = ["patient_id", "arm", "region", "baseline", "wk4", "wk8", "wk12"]
    return pd.DataFrame(rows, columns=cols)


NAN = np.nan
MONOTONE = _frame(
    [
        ["A", 0, 1, 8.0, -0.1, -0.2, -0.3],
        ["B", 0, 1, 8.0, -0.1, -0.2, NAN],
        ["C", 1, 2, 8.0, -0.1, NAN, NAN],
        ["D", 1, 2, 8.0, NAN, NAN, NAN],
        ["E", 1, 3, 8.0, -0.1, -0.2, -0.3],
    ]
)


def test_codes_and_monotonicity():
    assert pattern_codes(MONOTONE).tolist() == ["OOO", "OOM", "OMM", "MMM", "OOO"]
    assert is_monotone("OOM") and is_monotone("MMM") and not is_monotone("OMO")


def test_valid_data_passes():
    validate_monotone(MONOTONE)


def test_intermittent_pattern_names_the_patient():
    bad = MONOTONE.copy()
    bad.loc[1, "wk4"] = NAN
    bad.loc[1, "wk8"] = -0.2
    bad.loc[1, "wk12"] = -0.3
    with pytest.raises(ValueError, match="patient B"):
        validate_monotone(bad)


def test_first_offender_is_reported_with_the_count():
    bad = MONOTONE.copy()
    bad.loc[[0, 4], "wk8"] = NAN
    with pytest.raises(ValueError, match=r"patient A .*2 patient"):
        validate_monotone(bad)


def test_pattern_table_counts_by_arm_in_dropout_order():
    table = missing_pattern_table(MONOTONE)
    assert table["pattern"].tolist() == ["OOO", "OOM", "OMM", "MMM"]
    assert table["placebo"].tolist() == [1, 1, 0, 0]
    assert table["treatment"].tolist() == [1, 0, 1, 1]
    assert table["total"].tolist() == [2, 1, 1, 1]
