# Criteo Uplift v2.1 experiment

<!-- Motivation: written by me -->

This analysis asks whether treatment raises conversion in the randomized Criteo experiment. Conversion increased from 0.194% to 0.309%, a +0.115 pp lift and +59.4% relative change.

## Key findings

- Treatment assignment share was 85.000%; the SRM test passed.
- Conversion lift was +0.115 pp, p < 1e-100.
- Visit lift was +1.034 pp, p < 1e-100.
- The Response model has the highest AUUC in the held-out test set.
- 1,655,747 duplicate feature rows remain because the features are anonymized.

## Data

Criteo Uplift v2.1 contains 13,979,592 rows, 12 anonymized features, treatment, conversion, visit, and exposure. The observed treatment share is 85.000%. Download the dataset from [Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift) and save the uncompressed file as `data/raw/criteo-uplift-v2.1.csv`.

## Approach

Part 1 uses all rows and follows intent-to-treat analysis. It checks the 85/15 design with an SRM test, measures balance with SMD, tests conversion and visit, adjusts exploratory segment p-values with Benjamini-Hochberg, and reports power using the observed allocation.

Part 2 uses a fixed-seed 2M-row sample split into train, validation, and test. S-, T-, and X-learners use LightGBM. The response model and seeded random scores are evaluated on the same test set with Qini curves, AUUC, top-k uplift, and paired bootstrap comparisons.

## Results

| Metric | Control | Treatment | Lift | Relative lift | p-value | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Conversion | 0.194% | 0.309% | +0.115 pp | +59.4% | p < 1e-100 | +0.108 pp to +0.122 pp |
| Visit | 3.820% | 4.854% | +1.034 pp | +27.1% | p < 1e-100 | +1.006 pp to +1.063 pp |

Conversion is the primary outcome. Visit is secondary.

| Model | AUUC, 95% CI | Difference vs response model | Top-30% share, 95% CI | Break-even value |
|---|---:|---:|---:|---:|
| S-learner | 0.001014 [0.000635, 0.001392] | -0.000122 [-0.000174, -0.000074] | 83.407% [70.380%, 89.640%] | 2.89 |
| T-learner | 0.000914 [0.000555, 0.001288] | -0.000227 [-0.000385, -0.000081] | 76.343% [58.260%, 86.020%] | 3.16 |
| X-learner | 0.000978 [0.000529, 0.001329] | -0.000161 [-0.000242, -0.000067] | 78.710% [62.127%, 87.084%] | 3.06 |
| Response model | 0.001133 [0.000722, 0.001498] | +0.000000 [+0.000000, +0.000000] | 91.910% [85.165%, 96.567%] | 2.62 |
| Random | 0.000774 [0.000583, 0.000973] | -0.000357 [-0.000606, -0.000108] | 40.487% [28.542%, 57.007%] | 5.95 |

For visit, the best test AUUC was 0.008875. The visit-target models use the same split and evaluation procedure.

![Qini curve](results/figures/qini_curve.png)

![Segment lift](results/figures/segment_lift.png)

## Decision

DO NOT SHIP (blanket rollout). The test uses value_per_conversion = 1.00 and cost_per_treated_user = 0.01. The point incremental value is 0.0012 per treated user, and the break-even value per conversion is 8.68.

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
