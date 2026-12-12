"""Sequential regression multiple imputation for monotone dropout.

For every visit k and arm, the observed week-k values are regressed on baseline, region
and the earlier visits. A proper Bayesian draw of the parameters (sigma^2 from a scaled
inverse chi-square, beta from its conditional normal posterior) is taken once per
imputation, then the patients missing at visit k are imputed in visit order so later
visits condition on earlier imputed ones.

All randomness for imputation ``m`` is fixed in advance by ``draw_noise(seed, m, n)``
(uniforms for sigma^2, standard normals for beta and for the residuals). Re-using the
same noise for different analyses (MAR, jump-to-reference, any delta) is what makes the
comparisons between them noise-free common random numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .ancova import fit_ancova, fit_ols
from .patterns import validate_monotone
from .rubin import Pooled, pool
from .simulate import VISITS

N_VISITS = len(VISITS)
MAX_PARAMS = 4 + N_VISITS - 1  # intercept, baseline, 2 region dummies, earlier visits


@dataclass(frozen=True)
class Noise:
    """Pre-drawn randomness for one imputation."""

    u_sigma: np.ndarray  # (arm, visit) uniforms for the sigma^2 draw
    z_beta: np.ndarray  # (arm, visit, MAX_PARAMS) standard normals for the beta draw
    z_resid: np.ndarray  # (patient, visit) standard normals for the residuals


def draw_noise(seed: int, m: int, n: int) -> Noise:
    """Randomness for imputation ``m`` of a data set of ``n`` patients."""
    rng = np.random.default_rng([seed, m])
    return Noise(
        u_sigma=rng.random((2, N_VISITS)),
        z_beta=rng.standard_normal((2, N_VISITS, MAX_PARAMS)),
        z_resid=rng.standard_normal((n, N_VISITS)),
    )


def posterior_sigma2(s2: float, df: float, u: np.ndarray) -> np.ndarray:
    """Draws of sigma^2 | data: ``s2 * df / chi2_df`` via the chi-square quantile of ``u``.

    The mean of the draws is ``s2 * df / (df - 2)``.
    """
    return s2 * df / stats.chi2.ppf(u, df)


@dataclass(frozen=True)
class Imputation:
    """One completed data set: values per patient and visit, and which cells were imputed."""

    values: np.ndarray  # (n, visits)
    imputed: np.ndarray  # (n, visits) bool


def _covariates(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intercept, baseline and region dummies, shared by every visit model."""
    region = data["region"].to_numpy()
    levels = np.unique(region)
    cols = [np.ones(len(data)), data["baseline"].to_numpy(dtype=float)]
    cols += [(region == lvl).astype(float) for lvl in levels[1:]]
    return np.column_stack(cols), data["arm"].to_numpy(), region


def impute_monotone(
    data: pd.DataFrame, noise: Noise, model_arm: dict[int, int] | None = None
) -> Imputation:
    """Impute the holes of one data set.

    ``model_arm[a]`` names the arm whose regression imputes patients of arm ``a``; by
    default each arm uses its own (missing at random). ``reference.impute_j2r`` passes
    ``{0: 0, 1: 0}``.
    """
    validate_monotone(data)
    model_arm = model_arm or {0: 0, 1: 1}
    base, arm, _ = _covariates(data)
    observed = data[list(VISITS)].to_numpy(dtype=float)
    imputed = np.isnan(observed)
    values = observed.copy()
    for k in range(N_VISITS):
        for target in (0, 1):
            rows = (arm == target) & imputed[:, k]
            if not rows.any():
                continue
            source = model_arm[target]
            fit_rows = (arm == source) & ~imputed[:, k]
            x_fit = np.column_stack([base[fit_rows], values[fit_rows, :k]])
            beta_hat, xtx_inv, s2, df = fit_ols(x_fit, values[fit_rows, k])
            sigma2 = posterior_sigma2(s2, df, noise.u_sigma[source, k])
            chol = np.linalg.cholesky(xtx_inv)
            beta = beta_hat + np.sqrt(sigma2) * chol @ noise.z_beta[source, k, : len(beta_hat)]
            x_miss = np.column_stack([base[rows], values[rows, :k]])
            values[rows, k] = x_miss @ beta + np.sqrt(sigma2) * noise.z_resid[rows, k]
    return Imputation(values=values, imputed=imputed)


def pool_week12(data: pd.DataFrame, week12: list[np.ndarray]) -> Pooled:
    """Run the ANCOVA on each completed week-12 vector and pool with Rubin's rules."""
    arm = data["arm"].to_numpy()
    baseline = data["baseline"].to_numpy(dtype=float)
    region = data["region"].to_numpy()
    fits = [fit_ancova(y, arm, baseline, region) for y in week12]
    return pool([f.estimate for f in fits], [f.variance for f in fits], fits[0].df)


def run_imputations(
    data: pd.DataFrame, m: int, seed: int, model_arm: dict[int, int] | None = None
) -> list[Imputation]:
    """``m`` imputations of ``data`` with seeded common random numbers."""
    return [impute_monotone(data, draw_noise(seed, i, len(data)), model_arm) for i in range(m)]


def mi_effect(
    data: pd.DataFrame, m: int, seed: int, model_arm: dict[int, int] | None = None
) -> Pooled:
    """Week-12 treatment effect after ``m`` imputations, pooled by Rubin's rules."""
    imputations = run_imputations(data, m, seed, model_arm)
    return pool_week12(data, [imp.values[:, -1] for imp in imputations])
