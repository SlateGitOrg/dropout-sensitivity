"""Missing-data patterns and the monotonicity check the imputation relies on."""

from __future__ import annotations

import pandas as pd

from .simulate import ARM_LABELS, VISITS


def pattern_codes(data: pd.DataFrame) -> pd.Series:
    """One code per patient, e.g. ``OOM`` = week 4 and 8 observed, week 12 missing."""
    observed = data[list(VISITS)].notna()
    codes = observed.apply(lambda row: "".join("O" if v else "M" for v in row), axis=1)
    codes.index = data.index
    return codes


def is_monotone(code: str) -> bool:
    """True when no observed visit follows a missing one."""
    return "MO" not in code


def validate_monotone(data: pd.DataFrame) -> None:
    """Raise ``ValueError`` naming the first patient whose missing pattern is not monotone."""
    codes = pattern_codes(data)
    bad = [i for i, code in codes.items() if not is_monotone(code)]
    if bad:
        first = bad[0]
        pid = data.loc[first, "patient_id"]
        raise ValueError(
            f"patient {pid} has a non-monotone missing pattern {codes[first]} "
            f"({len(bad)} patient(s) affected); sequential imputation needs monotone dropout"
        )


def missing_pattern_table(data: pd.DataFrame) -> pd.DataFrame:
    """Patients per pattern and arm, ordered from fully observed to earliest dropout."""
    codes = pattern_codes(data)
    table = pd.crosstab(codes, data["arm"]).rename(columns=ARM_LABELS)
    for label in ARM_LABELS.values():
        if label not in table.columns:
            table[label] = 0
    table = table[list(ARM_LABELS.values())]
    table["total"] = table.sum(axis=1)
    table = table.rename_axis("pattern").reset_index()
    table["_order"] = table["pattern"].map(lambda c: (c.count("M"), c))
    return table.sort_values("_order").drop(columns="_order").reset_index(drop=True)
