# dropout-sensitivity

[![CI](https://github.com/SlateGitOrg/dropout-sensitivity/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/dropout-sensitivity/actions/workflows/ci.yml)

![dropout-sensitivity](assets/hero.png)

A delta-adjusted multiple-imputation tipping point for a type 2 diabetes trial's dropouts, with jump-to-reference sensitivity and Rubin's rules tested to the digit against a hand-worked case. The package simulates a 12-week, 420-patient trial on synthetic data (it keeps the full data so every method's error is measurable), imputes the dropouts by sequential Bayesian regression, and reports how large a departure from missing-at-random the treatment-arm dropouts would need before the week-12 efficacy result loses significance. Three notebooks answer the analytical questions end to end; a command line prints the whole comparison.

## The problem

A biostatistics team writing the sensitivity-analysis section of a trial report has to show regulators how far the efficacy conclusion depends on patients who dropped out. Completers-only and last-observation-carried-forward (LOCF) analyses are biased in directions that depend on why people left, and a primary analysis under missing at random (MAR) cannot be checked from the observed data. The tipping-point analysis answers a question clinicians can judge: how much worse than MAR predicts would the treatment-arm dropouts have to be for the result to lose significance.

The data is synthetic: 420 patients randomised 1:1 within 3 regions, baseline HbA1c about Normal(8.2, 0.8)%, mean change from baseline at weeks 4, 8 and 12 of -0.12 / -0.22 / -0.30 on placebo and -0.30 / -0.52 / -0.65 on treatment (true week-12 effect -0.35), residual SD 0.55 with AR(1) correlation 0.7. Dropout is monotone: about 12% of placebo patients by week 12, driven mainly by the last observed value (MAR), and about 22% of treatment patients, driven by the current unobserved value (MNAR: poor responders leave). `--mechanism mar` makes both arms MAR.

## How it works

```mermaid
flowchart TD
    A["Trial data with<br/>monotone dropout"] --> B["Pattern check<br/>(rejects intermittent gaps)"]
    B --> C["Sequential regression MI, M draws<br/>sigma2 ~ scaled inv-chi2, beta ~ normal posterior"]
    C --> D["MAR imputations"]
    C --> E["Jump-to-reference<br/>imputations"]
    D --> F["Delta grid: shift imputed<br/>treatment values<br/>(common random numbers)"]
    D --> G["ANCOVA per imputation"]
    E --> G
    F --> G
    G --> H["Rubin's rules<br/>Barnard-Rubin df, FMI"]
    H --> I["Bisection on delta<br/>for p = 0.05"]
    I --> J["Tipping delta"]
```

1. `patterns.py` tabulates the missing patterns and refuses non-monotone data, naming the first offending patient.
2. `mi.py` fits, for each arm and visit, a regression of the observed value on baseline, region and the earlier visits. Per imputation it draws sigma^2 from a scaled inverse chi-square and beta from its conditional normal, then imputes patients in visit order so later visits condition on earlier imputed ones.
3. `reference.py` imputes treatment-arm dropouts from the placebo-arm model given their own observed history (jump to reference).
4. `ancova.py` fits change ~ arm + baseline + region at week 12; `rubin.py` pools the M estimates with Rubin's rules and Barnard-Rubin degrees of freedom.
5. `tipping.py` adds delta (percentage points of HbA1c, positive = worse) to imputed treatment-arm values and bisects for the delta at which the pooled two-sided p-value reaches 0.05.
6. `naive.py` provides completers and LOCF for comparison; `evaluate.py` replicates whole trials to compare methods with the known full-data effect.

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

dropout-sensitivity analyse --seed 4 --m 50
pytest -q
```

The notebooks are in `notebooks/` and are committed without outputs; open them with any Jupyter front end that can use the environment above (`ipykernel` is in the dev extra).

## Example output

`dropout-sensitivity analyse --seed 4 --m 50`:

```text
Trial: 420 patients, MNAR dropout, seed 4, M = 50 imputations
Week-12 dropout: placebo 8.1%, treatment 20.5%
Full-data week-12 effect (known from the simulation): -0.366 (generating value -0.35)

Week-12 treatment effect on HbA1c change, treatment minus placebo (percentage points)
method        estimate  95% CI                   p
completers      -0.446  (-0.551, -0.340)    0.0000
LOCF            -0.320  (-0.423, -0.217)    0.0000
MAR-MI          -0.427  (-0.532, -0.323)    0.0000
J2R             -0.354  (-0.462, -0.247)    0.0000

Delta-adjusted MAR imputation (delta added to imputed treatment-arm values)
  delta    effect        p
  0.000    -0.427   0.0000
  0.100    -0.407   0.0000
  0.200    -0.386   0.0000
  0.300    -0.366   0.0000
  0.400    -0.345   0.0000
  0.500    -0.325   0.0000
  0.600    -0.304   0.0000
  0.700    -0.284   0.0000
  0.800    -0.263   0.0000
  0.900    -0.243   0.0001
  1.000    -0.222   0.0003
  1.100    -0.202   0.0014
  1.200    -0.181   0.0051
  1.300    -0.161   0.0153
  1.400    -0.140   0.0389
  1.500    -0.120   0.0854
  1.600    -0.099   0.1647
  1.700    -0.079   0.2829
  1.800    -0.058   0.4395
  1.900    -0.038   0.6264
  2.000    -0.017   0.8300
Tipping delta: 1.430 percentage points of HbA1c
```

In this trial the full-data effect is -0.366. Completers and MAR imputation are more favourable to the drug (-0.446 and -0.427) because treatment patients with poor responses left, LOCF and jump-to-reference are less favourable, and the result stays significant until the treatment-arm dropouts are about 1.43 percentage points of HbA1c worse than MAR predicts. Across 20 simulated MNAR trials the notebooks measure the average error against each trial's own full-data effect: completers -0.098, MAR-MI -0.083, LOCF +0.019, jump-to-reference about 0.000. Under MAR, 100 trials with M = 20 give 96% coverage of the -0.35 generating effect.

## Design decisions

- **Proper imputation, not just regression predictions.** Every imputation draws sigma^2 and beta from their posterior before drawing residuals. Without the parameter draws the between-imputation variance is too small and Rubin's total variance is too narrow. A test checks the mean of 5,000 sigma^2 draws against s^2 (n - p) / (n - p - 2).
- **Common random numbers across analyses.** All randomness of imputation m is fixed by `(seed, m)` as uniforms and standard normals. MAR, jump-to-reference and every delta reuse them, so p(delta) is a smooth monotone function and the tipping point is a deterministic function of the seed. The cost is that the noise is not independent between methods, which is what makes their differences interpretable.
- **Delta applies to imputed values only and does not propagate through the regression chain.** The MAR chain is drawn once and delta is added afterwards at every missing treatment visit, so the week-12 shift is exactly delta and delta = 0 is identical to MAR-MI. Adding delta inside the chain would compound the shift through the lag coefficients and make delta hard to explain to a clinician.
- **Jump to reference uses the placebo regression given the patient's own history.** It needs no tuning parameter and is conservative, but the treatment dropout's earlier benefit still carries through the lag coefficients, so it is not the same as imputing placebo-arm means.
- **Barnard-Rubin degrees of freedom.** Rubin's original degrees of freedom ignore the size of the complete-data sample and can exceed it. The Barnard-Rubin version combines them with the observed-data df, and with no missing data it falls back to the complete-data df times (df + 1) / (df + 3).
- **Placebo dropout differs between the MAR and MNAR mechanisms.** The MAR mechanism uses slope 1.8 on the last observed change in both arms; the MNAR mechanism uses 0.8 in the placebo arm (still the last observed change) and 2.5 on the current, unobserved change in the treatment arm. The placebo slope is chosen so the placebo arm stays close to MAR and the MNAR bias comes from the treatment arm. The ordering completers < MAR-MI < full-data under MNAR holds by about 0.013 in the 20-replicate study, so it depends on these constants.
- **Monotone dropout only.** Sequential imputation is exact for monotone patterns. Intermittent gaps are rejected with the patient's id instead of being silently imputed by a different method.

## Testing

```bash
pytest -q
```

66 tests, covering: Rubin's rules against the hand-worked fixture (estimates 1.0, 1.2, 1.1, variances 0.04, 0.05, 0.045, df 100 give Q-bar 1.1, B 0.01, T 0.058333, Barnard-Rubin df 25.418); MI with no missing data equal to the complete-data ANCOVA; the monotone check; delta = 0 reproducing MAR-MI and the raw imputed week-12 values, monotone p(delta) over a 21-point grid and bisection against an independent root finder; MAR coverage over 100 replicates; completers' optimism, the ordering of MAR-MI and J2R under MNAR over 20 replicates; the tipping delta for seed 4; LOCF and completers on a 5-patient fixture; the CLI; and headless nbclient execution of every notebook with the summary cell compared against the package and a check that committed notebooks have no outputs. The notebook and replicate tests take about a minute in total.

## Project layout

```text
src/dropout_sensitivity/
  simulate.py    generator: trial with full data, MAR or MNAR monotone dropout
  patterns.py    missing-pattern table and monotone validator
  mi.py          sequential Bayesian regression imputation, common random numbers
  reference.py   jump-to-reference imputation
  ancova.py      week-12 ANCOVA with SE and residual df
  naive.py       completers and LOCF analyses
  rubin.py       Rubin's rules, Barnard-Rubin df, fraction of missing information
  tipping.py     delta-adjusted MI, p(delta) grid, bisection for the tipping delta
  evaluate.py    replicated trials, coverage and bias against the full data
  report.py      one full analysis and its text rendering
  cli.py         dropout-sensitivity analyse
notebooks/       three notebooks, committed without outputs
tests/           unit, statistical-property, CLI and notebook-execution tests
```

## License

MIT, see `LICENSE`.
