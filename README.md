# Criteo uplift experiment

This project analyzes the randomized Criteo marketing experiment, tests whether treatment should ship, and estimates individual treatment uplift for targeting. The treatment variable is randomized assignment; all experiment estimates are intent-to-treat and never condition on `exposure`.

## Reproduce

Requires Python 3.11. Create an environment, install `requirements.txt`, then run `make all`. The pipeline caches data under `data/raw/` (ignored by git), writes all measured values to `results/metrics.json`, executes the two notebooks, generates figures, and runs tests. The downloader tries `sklift.datasets.fetch_criteo`, then a Hugging Face copy, then records a fallback clearly in `data/raw/SOURCE.txt` if those sources are unavailable. If memory is constrained, uplift modeling uses the fixed-seed sample specified in `config.yaml`; Part 1 uses the full loaded dataset.

## Methods

SRM is tested against the documented approximately 85% treatment design ratio, not 50/50. Balance is judged using standardized mean differences, with |SMD| > 0.1 flagged. The primary outcome is conversion and the secondary outcome is visit when available. The primary null is equal conversion rates; the alternative is unequal rates. Power is two-sided, alpha 0.05 and 0.80 power, with the observed unequal allocation. Segment tests are exploratory and use one Benjamini–Hochberg family containing visit and every segment test.

S-, T-, and X-learners use LightGBM and are implemented in `src/uplift.py`; the X-learner uses the observed constant propensity. AUUC is the trapezoidal integral of cumulative incremental conversions per test-population fraction. The random baseline is zero on that scale. Top-k business impact is `(treated CR - control CR within top k) * n_top / ((treated CR - control CR) * n_test)` and may exceed 100%.

## Results

The following table is generated from `results/metrics.json` by `src/summary.py`; no metric is hardcoded in this document. Run `python -m src.summary` for the complete headline output.

| Quantity | Value |
|---|---|
| Dataset and sampling | Hillstrom MineThatData E-Mail Analytics And Data Mining Challenge, public CSV; Mens E-Mail versus No E-Mail arms.; 42613 rows used |
| Control / treatment n | 21306 / 21307 |
| Conversion rates | 0.005726086548390125 / 0.01253109306800582 |
| Conversion lift / p-value / 95% CI | 0.006805006519615695 / 1.5232235005955427e-13 / 0.005000171380452313 to 0.008609841658779076 |
| Best model / AUUC | plain_response / 0.00408101778585917 |


![Qini/AUUC comparison](results/figures/qini_curve.png)

The ship decision is based on the primary conversion test plus the explicit assumptions in `config.yaml`: `value_per_conversion` and `cost_per_treated_user` are illustrative assumptions, not real Criteo economics. Break-even cost per treated user is the observed incremental conversion rate times the assumed value per conversion.

## Limitations

Features are anonymized. There is no pre-experiment outcome for CUPED. Conversion is a short-horizon outcome and may be rare. The causal estimand is intent-to-treat. Uplift model quality is observational within randomized test arms and should be validated with a holdout experiment before deployment.

