"""Rubin's rules with Barnard-Rubin degrees of freedom."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Pooled:
    """Multiple-imputation inference for one scalar estimand."""

    m: int
    estimate: float  # Q-bar, mean of the per-imputation estimates
    within: float  # U-bar, mean of the per-imputation variances
    between: float  # B, sample variance of the estimates
    total: float  # T = U-bar + (1 + 1/m) B
    df: float  # Barnard-Rubin degrees of freedom
    fmi: float  # fraction of missing information

    @property
    def se(self) -> float:
        return float(np.sqrt(self.total))

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        q = stats.t.ppf(0.5 + level / 2, self.df)
        return self.estimate - q * self.se, self.estimate + q * self.se

    @property
    def p_value(self) -> float:
        return float(2 * stats.t.sf(abs(self.estimate) / self.se, self.df))


def pool(estimates, variances, df_complete: float) -> Pooled:
    """Pool ``m`` estimates and their within-imputation variances.

    ``df_complete`` is the degrees of freedom the complete-data analysis would have.
    """
    q = np.asarray(estimates, dtype=float)
    u = np.asarray(variances, dtype=float)
    m = len(q)
    if m < 2 or len(u) != m:
        raise ValueError("pooling needs at least two imputations with matching variances")
    q_bar = float(q.mean())
    u_bar = float(u.mean())
    b = float(q.var(ddof=1))
    t = u_bar + (1 + 1 / m) * b
    lam = (1 + 1 / m) * b / t  # proportion of the variance due to missing data
    df_obs = (df_complete + 1) / (df_complete + 3) * df_complete * (1 - lam)
    df = df_obs if lam == 0 else 1.0 / (lam**2 / (m - 1) + 1.0 / df_obs)
    r = (1 + 1 / m) * b / u_bar
    fmi = (r + 2 / (df + 3)) / (r + 1)
    return Pooled(m=m, estimate=q_bar, within=u_bar, between=b, total=t, df=df, fmi=fmi)
