# Ad incrementality on Criteo: A/B test analysis and uplift modeling

## Motivation

I wanted to work on a question every marketing and growth team faces: does a campaign actually cause more conversions, and if it does, who should receive it? I used Criteo's public randomized experiment because it is large enough to test both the A/B analysis and the targeting models properly.

This analysis asks whether treatment raises conversion in the randomized Criteo experiment. Conversion increased from 0.194% to 0.309%, a +0.115 pp lift and +59.4% relative change.

## Key findings

- Randomization checks passed: SRM p = 0.999; max |SMD| 0.049.
- Conversion rose +0.115 pp, from 0.194% to 0.309%; 95% CI +0.108 pp to +0.122 pp.
- Blanket rollout breaks even only at $8.68 per conversion, so it was not shipped under the stated assumptions.
- In conversion AUUC, the response model beat the S-, T-, and X-learners by paired bootstrap. Its top 30% captured 91.9% of incremental conversions, with CI 85.2% to 96.6%, and reduced break-even to $2.62.
- For visit, the learners and response model are statistically tied.

## Data

Criteo Uplift v2.1 contains 13,979,592 rows, 12 anonymized features, treatment, conversion, visit, and exposure. The observed treatment share is 85.0%. Download the dataset from [Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift) and save the uncompressed file as `data/raw/criteo-uplift-v2.1.csv`.

## Approach

Part 1 uses all rows and follows intent-to-treat analysis. It checks the 85/15 design with an SRM test, measures balance with SMD, tests conversion and visit, adjusts exploratory segment p-values with Benjamini-Hochberg, and reports power using the observed allocation.

Part 2 uses a fixed-seed 2M-row sample split into train, validation, and test. S-, T-, and X-learners use LightGBM. The response model and seeded random scores are evaluated on the same test set with Qini curves, AUUC, top-k uplift, and paired bootstrap comparisons.

## Results

| Metric | Control | Treatment | Lift | Relative lift | p-value | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Conversion | 0.194% | 0.309% | +0.115 pp | +59.4% | p < 1e-100 | +0.108 pp to +0.122 pp |
| Visit | 3.82% | 4.85% | +1.03 pp | +27.1% | p < 1e-100 | +1.01 pp to +1.06 pp |

Conversion is the primary outcome. Visit is secondary.

| Model | AUUC, 95% CI | Difference vs response model | Top-30% share, 95% CI | Break-even value per conversion (top 30%) |
|---|---:|---:|---:|---:|
| S-learner | 0.001014 [0.000635, 0.001392] | -0.000122 [-0.000174, -0.000074] | 83.4% [70.4%, 89.6%] | $2.89 |
| T-learner | 0.000914 [0.000555, 0.001288] | -0.000227 [-0.000385, -0.000081] | 76.3% [58.3%, 86.0%] | $3.16 |
| X-learner | 0.000978 [0.000529, 0.001329] | -0.000161 [-0.000242, -0.000067] | 78.7% [62.1%, 87.1%] | $3.06 |
| Response model | 0.001133 [0.000722, 0.001498] | baseline | 91.9% [85.2%, 96.6%] | $2.62 |
| Random | 0.000774 [0.000583, 0.000973] | -0.000357 [-0.000606, -0.000108] | 40.5% [28.5%, 57.0%] | $5.95 |

For visit, the best test AUUC was 0.008875. The visit-target models use the same split and evaluation procedure.

![Qini curve](results/figures/qini_curve.png)

![Segment lift](results/figures/segment_lift.png)

## Decision

DO NOT SHIP (blanket rollout). Under the assumptions of $1.00 per conversion and $0.01 per treated user, blanket rollout breaks even only at $8.68 per conversion.

## Limitations

- Features are anonymized, so duplicate feature rows are retained.
- Conversion is rare and the analysis covers one experiment period.
- Uplift scores need validation in a new holdout experiment before targeting.

## Reproduce

### Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
make all
```

Or run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_all.ps1`.

### Mac/Linux

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make all
```

The CSV is read from `data/raw/criteo-uplift-v2.1.csv`. The full dataset is used for the experiment analysis. Uplift modeling uses the fixed-seed sample recorded in `results/metrics.json`.

## Project structure

```text
src/                 Analysis, modeling, plots, and report generation
tests/               Statistical and uplift tests
notebooks/           Narrative reports backed by saved metrics and figures
results/             Metrics and generated figures
data/raw/            Local Criteo CSV, not committed
```
