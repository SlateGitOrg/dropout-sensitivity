"""Week-12 ANCOVA: change ~ arm + baseline + region."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

ARM_COLUMN = 1  # index of the treatment coefficient in the design matrix


@dataclass(frozen=True)
class AncovaFit:
    """Treatment-minus-placebo effect with its standard error and residual df."""

    estimate: float
    se: float
    df: int

    @property
    def variance(self) -> float:
        return self.se**2

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        q = stats.t.ppf(0.5 + level / 2, self.df)
        return self.estimate - q * self.se, self.estimate + q * self.se

    @property
    def p_value(self) -> float:
        return float(2 * stats.t.sf(abs(self.estimate / self.se), self.df))


def design_matrix(arm: np.ndarray, baseline: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Columns: intercept, arm (1 = treatment), baseline, then region dummies.

    The lowest region is the reference level, so the layout depends only on
    the regions present.
    """
    levels = np.unique(region)
    dummies = [(region == lvl).astype(float) for lvl in levels[1:]]
    return np.column_stack([np.ones(len(arm)), arm.astype(float), baseline, *dummies])


def fit_ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Least squares: coefficients, (X'X)^-1, residual variance and residual df."""
    n, p = x.shape
    df = n - p
    if df <= 0:
        raise ValueError(f"need more than {p} observations to fit {p} parameters, got {n}")
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta
    return beta, xtx_inv, float(resid @ resid) / df, df


def fit_ancova(
    y: np.ndarray, arm: np.ndarray, baseline: np.ndarray, region: np.ndarray
) -> AncovaFit:
    """Fit the week-12 ANCOVA on complete vectors."""
    x = design_matrix(arm, baseline, region)
    beta, xtx_inv, s2, df = fit_ols(x, np.asarray(y, dtype=float))
    return AncovaFit(estimate=float(beta[ARM_COLUMN]), se=float(np.sqrt(s2 * xtx_inv[1, 1])), df=df)
