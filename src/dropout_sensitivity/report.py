"""One full analysis of a simulated trial: the table the CLI prints and the notebooks use."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .ancova import fit_ancova
from .mi import mi_effect
from .naive import completers_effect, locf_effect
from .patterns import missing_pattern_table
from .reference import j2r_effect
from .simulate import TRUE_EFFECT, VISITS, Trial, simulate_trial
from .tipping import DEFAULT_GRID, delta_curve, tipping_delta


@dataclass(frozen=True)
class Row:
    method: str
    estimate: float
    lower: float
    upper: float
    p_value: float


@dataclass(frozen=True)
class Report:
    trial: Trial
    m: int
    rows: list[Row]
    full_data_effect: float
    grid: list[tuple[float, float, float]]  # (delta, effect, p)
    tipping_delta: float | None
    fmi: float
    patterns: pd.DataFrame

    def row(self, method: str) -> Row:
        return next(r for r in self.rows if r.method == method)

    def summary(self) -> dict:
        """Rounded numbers for the notebooks' summary cells."""
        return {
            "estimates": {r.method: round(r.estimate, 4) for r in self.rows},
            "p_values": {r.method: round(r.p_value, 4) for r in self.rows},
            "full_data_effect": round(self.full_data_effect, 4),
            "tipping_delta": None if self.tipping_delta is None else round(self.tipping_delta, 3),
            "fmi": round(self.fmi, 4),
            "dropout_placebo": round(self.trial.dropout_rate(0), 4),
            "dropout_treatment": round(self.trial.dropout_rate(1), 4),
        }


def analyse(seed: int, m: int, mechanism: str = "mnar", grid=DEFAULT_GRID) -> Report:
    """Simulate a trial and run completers, LOCF, MAR-MI, J2R and the tipping-point analysis."""
    trial = simulate_trial(seed, mechanism)
    data = trial.data
    completers = completers_effect(data)
    locf = locf_effect(data)
    mar = mi_effect(data, m, seed)
    j2r = j2r_effect(data, m, seed)
    rows = []
    for name, est in (("completers", completers), ("LOCF", locf), ("MAR-MI", mar), ("J2R", j2r)):
        lo, hi = est.ci()
        rows.append(Row(name, est.estimate, lo, hi, est.p_value))
    curve = delta_curve(data, m, seed)
    table = []
    for d in grid:
        pooled = curve.pooled(d)
        table.append((d, pooled.estimate, pooled.p_value))
    full = trial.full
    full_fit = fit_ancova(
        full[VISITS[-1]].to_numpy(),
        full["arm"].to_numpy(),
        full["baseline"].to_numpy(),
        full["region"].to_numpy(),
    )
    return Report(
        trial=trial,
        m=m,
        rows=rows,
        full_data_effect=full_fit.estimate,
        grid=table,
        tipping_delta=tipping_delta(curve, grid),
        fmi=mar.fmi,
        patterns=missing_pattern_table(data),
    )


def format_report(report: Report) -> str:
    """Plain-text rendering used by the CLI."""
    t = report.trial
    lines = [
        f"Trial: {len(t.data)} patients, {t.mechanism.upper()} dropout, seed {t.seed}, "
        f"M = {report.m} imputations",
        f"Week-12 dropout: placebo {t.dropout_rate(0):.1%}, treatment {t.dropout_rate(1):.1%}",
        f"Full-data week-12 effect (known from the simulation): {report.full_data_effect:+.3f}"
        f" (generating value {TRUE_EFFECT:+.2f})",
        "",
        "Week-12 treatment effect on HbA1c change, treatment minus placebo (percentage points)",
        f"{'method':<12}{'estimate':>10}  {'95% CI':<18}{'p':>8}",
    ]
    for r in report.rows:
        ci = f"({r.lower:+.3f}, {r.upper:+.3f})"
        lines.append(f"{r.method:<12}{r.estimate:>+10.3f}  {ci:<18}{r.p_value:>8.4f}")
    lines += [
        "",
        "Delta-adjusted MAR imputation (delta added to imputed treatment-arm values)",
        f"{'delta':>7}{'effect':>10}{'p':>9}",
    ]
    for delta, effect, p in report.grid:
        lines.append(f"{delta:>7.3f}{effect:>+10.3f}{p:>9.4f}")
    if report.tipping_delta is None:
        lines.append("Tipping delta: none on the grid")
    else:
        lines.append(f"Tipping delta: {report.tipping_delta:.3f} percentage points of HbA1c")
    return "\n".join(lines)
