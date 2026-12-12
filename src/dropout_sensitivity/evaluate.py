"""Replicated simulation studies: how far each method lands from the known full-data effect."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ancova import fit_ancova
from .mi import mi_effect
from .naive import completers_effect, locf_effect
from .reference import j2r_effect
from .simulate import TRUE_EFFECT, VISITS, simulate_trial


def replicate_study(
    n_rep: int, m: int, mechanism: str, seed0: int = 1000, with_j2r: bool = True
) -> pd.DataFrame:
    """One row per replicate: every method's estimate, the full-data effect, MAR-MI interval."""
    rows = []
    for rep in range(n_rep):
        seed = seed0 + rep
        trial = simulate_trial(seed, mechanism)
        full = trial.full
        truth = fit_ancova(
            full[VISITS[-1]].to_numpy(),
            full["arm"].to_numpy(),
            full["baseline"].to_numpy(),
            full["region"].to_numpy(),
        ).estimate
        mar = mi_effect(trial.data, m, seed)
        lo, hi = mar.ci()
        rows.append(
            {
                "seed": seed,
                "full_data": truth,
                "completers": completers_effect(trial.data).estimate,
                "locf": locf_effect(trial.data).estimate,
                "mar_mi": mar.estimate,
                "mar_lo": lo,
                "mar_hi": hi,
                "j2r": j2r_effect(trial.data, m, seed).estimate if with_j2r else np.nan,
            }
        )
    return pd.DataFrame(rows)


def coverage(study: pd.DataFrame, target: float = TRUE_EFFECT) -> float:
    """Share of MAR-MI intervals containing ``target`` (default: the generating effect)."""
    return float(((study["mar_lo"] <= target) & (target <= study["mar_hi"])).mean())


def mean_bias(study: pd.DataFrame, column: str) -> float:
    """Average error of a method against the full-data effect of the same replicate."""
    return float((study[column] - study["full_data"]).mean())
