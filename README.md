# Criteo Uplift v2.1 experiment

This project analyzes the local randomized Criteo Uplift v2.1 experiment, decides whether treatment should ship, and estimates individual treatment uplift for targeting. Treatment is randomized assignment; all estimates are intent-to-treat and never condition on `exposure`.

## Reproduce

Requires Python 3.11. The required uncompressed CSV must already exist at `data/raw/criteo-uplift-v2.1.csv`; downloads are disabled. Run `make all`, or `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_all.ps1`. The full dataset is used for Part 1. Uplift modeling uses the fixed-seed sample documented in the generated metrics. Results are written to `results/metrics.json`, figures to `results/figures/`, notebooks are executed in place, and tests run at the end.

## Methods

The Criteo AI Lab design ratio is recorded in `metrics.json` and used for the SRM goodness-of-fit test. Balance is judged by standardized mean differences for all pre-treatment features, with the configured threshold flagged. Conversion is primary and visit is secondary. The hypotheses, power analysis, actual allocation, MDE, chosen MDE, and required sample size are recorded in `metrics.json`. Segment tests are exploratory and use one Benjamini–Hochberg family containing the secondary metric and all segment tests.

S-, T-, and X-learners use LightGBM and are implemented in `src/uplift.py`; validation is used for early stopping and the test set is held out for evaluation. The X-learner uses the observed constant propensity. AUUC is the trapezoidal integral of the cumulative incremental-conversions curve over the test-population fraction and is not oracle-normalized. Random targeting is zero AUUC on that scale. Top-k business impact is `(treated CR - control CR within top k) * n in top k / ((treated CR - control CR) * n in full test)`; random equals k and the result can exceed one.

## Results

The following table is generated from `results/metrics.json` by `src/readme.py`; no observed result is hand-entered here. Run `python -m src.summary` for the complete headline output.

| Quantity | Value |
|---|---|
| Dataset and sampling | Criteo Uplift v2.1; 2000000 rows used |
| Control / treatment n | 2096937 / 11882655 |
| Conversion rates | 0.0019375880152813366 / 0.0030894610674129645 |
| Conversion lift / p-value / 95% CI | 0.0011518730521316279 / 7.30826328583868e-179 / 0.0010845057902364738 to 0.001219240314026782 |
| Best model / AUUC | plain_response / 0.0011325781212799197 |


Best model and statistical tie status: plain_response (statistical tie: False)

Ship decision and reason: DO NOT SHIP (blanket rollout); the lower 95% CI incremental value per treated user does not exceed cost_per_treated_user or the test is not significant

Duplicate feature rows: 1655747 duplicate feature rows were retained; anonymized features were not removed.


![Qini curve](results/figures/qini_curve.png)

The ship decision uses the explicitly labeled ASSUMPTIONS in `config.yaml`: `value_per_conversion` and `cost_per_treated_user` are not Criteo economics. The break-even cost is generated from the observed incremental conversion rate and the configured value assumption.

## Limitations

Features are anonymized. There is no pre-experiment outcome for CUPED. Conversion is rare and short-horizon. The causal estimand is intent-to-treat. Uplift model quality should be validated with a holdout experiment before deployment.
