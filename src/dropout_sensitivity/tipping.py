"""Delta-adjusted multiple imputation and the tipping point.

A delta (percentage points of HbA1c, positive = worse) is added to every imputed
treatment-arm value at every missing visit. Because the MAR imputations are drawn once
and re-used for every delta (common random numbers), the pooled estimate moves linearly
with delta and p(delta) is a smooth function of it: the tipping point is a deterministic
function of the seed, found by bisection instead of by a noisy crossing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .mi import Imputation, pool_week12, run_imputations
from .rubin import Pooled

DEFAULT_GRID = tuple(round(0.1 * i, 3) for i in range(21))  # 0 .. 2.0
ALPHA = 0.05


def apply_delta(data: pd.DataFrame, imputation: Imputation, delta: float) -> np.ndarray:
    """Week-12 vector with ``delta`` added to imputed values of treatment patients.

    The shift is applied at every missing visit; only week 12 enters the analysis.
    """
    treated = data["arm"].to_numpy() == 1
    shifted = imputation.values + delta * (imputation.imputed & treated[:, None])
    return shifted[:, -1]


@dataclass(frozen=True)
class DeltaCurve:
    """MAR imputations prepared once, evaluated at any delta."""

    data: pd.DataFrame
    imputations: list[Imputation]

    def pooled(self, delta: float) -> Pooled:
        return pool_week12(self.data, [apply_delta(self.data, i, delta) for i in self.imputations])

    def p_value(self, delta: float) -> float:
        return self.pooled(delta).p_value


def delta_curve(data: pd.DataFrame, m: int, seed: int) -> DeltaCurve:
    return DeltaCurve(data=data, imputations=run_imputations(data, m, seed))


def p_values(curve: DeltaCurve, grid=DEFAULT_GRID) -> list[float]:
    return [curve.p_value(d) for d in grid]


def tipping_delta(
    curve: DeltaCurve, grid=DEFAULT_GRID, alpha: float = ALPHA, tol: float = 1e-4
) -> float | None:
    """Smallest delta at which the pooled two-sided p-value reaches ``alpha``.

    The grid brackets the first crossing and bisection refines it. Returns ``None`` when
    the result is already non-significant at delta 0 or never loses significance on the grid.
    """
    ps = p_values(curve, grid)
    if ps[0] >= alpha:
        return None
    for i in range(1, len(grid)):
        if ps[i] >= alpha:
            lo, hi = grid[i - 1], grid[i]
            break
    else:
        return None
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if curve.p_value(mid) >= alpha:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
