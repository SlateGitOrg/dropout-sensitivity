"""Synthetic 12-week type 2 diabetes trial with monotone dropout.

Outcome: change in HbA1c (percentage points) from baseline at weeks 4, 8 and 12.
Lower is better, so a negative treatment-minus-placebo difference favours the drug.
The generator keeps the full data, so every method's error can be measured against
the effect the trial would have estimated had nobody dropped out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_PATIENTS = 420
N_REGIONS = 3
VISITS = ("wk4", "wk8", "wk12")
ARM_LABELS = {0: "placebo", 1: "treatment"}

BASELINE_MEAN = 8.2
BASELINE_SD = 0.8
BASELINE_SLOPE = -0.10  # a higher baseline loses a little more HbA1c
REGION_SHIFT = np.array([0.0, 0.08, -0.08])
MEAN_CHANGE = {
    0: np.array([-0.12, -0.22, -0.30]),
    1: np.array([-0.30, -0.52, -0.65]),
}
TRUE_EFFECT = float(MEAN_CHANGE[1][2] - MEAN_CHANGE[0][2])  # -0.35 at week 12
RESIDUAL_SD = 0.55
AR1_RHO = 0.7

# Dropout: P(leave before visit k | still in the trial) = expit(intercept + slope * x)
# where x is the HbA1c change the patient would show at visit k (MNAR) or the last
# observed change (MAR; 0 before the first visit). Higher x means a poorer response.
# Intercepts are calibrated so about 12% of placebo and 22% of treatment patients
# have left by week 12 (see tests/test_simulate.py).
# The MNAR placebo slope (0.8) is deliberately weaker than the MAR one (1.8): it keeps the
# placebo arm close to MAR so the MNAR bias comes from the treatment arm, and it keeps the
# completers < MAR-MI < full-data ordering (a margin of about 0.013 in the README study).
DROPOUT = {
    # (mechanism, arm): (intercept, slope, driver)
    ("mar", 0): (-3.23, 1.8, "last"),
    ("mar", 1): (-2.23, 1.8, "last"),
    ("mnar", 0): (-3.08, 0.8, "last"),
    ("mnar", 1): (-1.88, 2.5, "current"),
}


@dataclass(frozen=True)
class Trial:
    """A simulated trial: the analysable data with holes, and the full data."""

    data: pd.DataFrame
    full: pd.DataFrame
    mechanism: str
    seed: int

    def dropout_rate(self, arm: int) -> float:
        rows = self.data["arm"] == arm
        return float(self.data.loc[rows, VISITS[-1]].isna().mean())


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _ar1_cholesky() -> np.ndarray:
    idx = np.arange(len(VISITS))
    corr = AR1_RHO ** np.abs(idx[:, None] - idx[None, :])
    return np.linalg.cholesky(corr)


def simulate_trial(seed: int, mechanism: str = "mnar", n: int = N_PATIENTS) -> Trial:
    """Simulate a two-arm trial; ``mechanism`` is ``"mnar"`` (default) or ``"mar"``."""
    if mechanism not in ("mar", "mnar"):
        raise ValueError(f"mechanism must be 'mar' or 'mnar', got {mechanism!r}")
    if n % (2 * N_REGIONS):
        raise ValueError(f"n must be a multiple of {2 * N_REGIONS}, got {n}")
    rng = np.random.default_rng(seed)

    region = np.repeat(np.arange(1, N_REGIONS + 1), n // N_REGIONS)
    arm = np.zeros(n, dtype=int)
    per_region = n // N_REGIONS
    for r in range(N_REGIONS):  # 1:1 within each region
        arm[r * per_region : (r + 1) * per_region] = rng.permutation(
            np.repeat([0, 1], per_region // 2)
        )
    baseline = rng.normal(BASELINE_MEAN, BASELINE_SD, n)

    mean = np.vstack([MEAN_CHANGE[a] for a in arm])
    mean = mean + BASELINE_SLOPE * (baseline - BASELINE_MEAN)[:, None]
    mean = mean + REGION_SHIFT[region - 1][:, None]
    noise = rng.standard_normal((n, len(VISITS))) @ _ar1_cholesky().T * RESIDUAL_SD
    y = mean + noise

    uniforms = rng.random((n, len(VISITS)))
    observed = y.copy()
    present = np.ones(n, dtype=bool)
    previous = np.zeros(n)
    for k in range(len(VISITS)):
        logit = np.empty(n)
        for a in (0, 1):
            intercept, slope, driver = DROPOUT[(mechanism, a)]
            x = y[:, k] if driver == "current" else previous
            logit = np.where(arm == a, intercept + slope * x, logit)
        leaves = present & (uniforms[:, k] < _expit(logit))
        observed[leaves, k:] = np.nan
        present &= ~leaves
        previous = y[:, k]

    ids = [f"P{i + 1:03d}" for i in range(n)]
    head = pd.DataFrame(
        {"patient_id": ids, "arm": arm, "region": region, "baseline": baseline.round(3)}
    )
    full = pd.concat([head, pd.DataFrame(y.round(3), columns=list(VISITS))], axis=1)
    data = pd.concat([head, pd.DataFrame(observed.round(3), columns=list(VISITS))], axis=1)
    return Trial(data=data, full=full, mechanism=mechanism, seed=seed)
