"""The two single-imputation analyses a regulator will ask about: completers and LOCF."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ancova import AncovaFit, fit_ancova
from .simulate import VISITS


def completers_effect(data: pd.DataFrame) -> AncovaFit:
    """ANCOVA on the patients who have a week-12 value."""
    rows = data[VISITS[-1]].notna()
    d = data[rows]
    return fit_ancova(
        d[VISITS[-1]].to_numpy(),
        d["arm"].to_numpy(),
        d["baseline"].to_numpy(),
        d["region"].to_numpy(),
    )


def locf_values(data: pd.DataFrame) -> np.ndarray:
    """Week-12 values with the last observed change carried forward.

    A patient with no post-baseline visit carries the baseline change, 0.
    """
    values = data[list(VISITS)].to_numpy(dtype=float)
    out = np.zeros(len(values))
    for i, row in enumerate(values):
        seen = row[~np.isnan(row)]
        out[i] = seen[-1] if len(seen) else 0.0
    return out


def locf_effect(data: pd.DataFrame) -> AncovaFit:
    """ANCOVA on all patients after last-observation-carried-forward."""
    return fit_ancova(
        locf_values(data),
        data["arm"].to_numpy(),
        data["baseline"].to_numpy(),
        data["region"].to_numpy(),
    )
