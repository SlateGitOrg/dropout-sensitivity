"""Jump-to-reference (J2R) imputation.

Treatment-arm dropouts are imputed from the placebo-arm model, conditional on their own
observed history: from the moment they leave they behave like placebo patients with the
same past. This is a conservative, clinically readable departure from missing at random
and needs no tuning parameter.
"""

from __future__ import annotations

import pandas as pd

from .mi import Imputation, Noise, impute_monotone, pool_week12, run_imputations
from .rubin import Pooled

J2R_MODEL_ARM = {0: 0, 1: 0}


def impute_j2r(data: pd.DataFrame, noise: Noise) -> Imputation:
    """One jump-to-reference imputation (placebo dropouts still use the placebo model)."""
    return impute_monotone(data, noise, J2R_MODEL_ARM)


def j2r_effect(data: pd.DataFrame, m: int, seed: int) -> Pooled:
    """Week-12 effect under jump-to-reference, pooled by Rubin's rules."""
    imputations = run_imputations(data, m, seed, J2R_MODEL_ARM)
    return pool_week12(data, [imp.values[:, -1] for imp in imputations])
