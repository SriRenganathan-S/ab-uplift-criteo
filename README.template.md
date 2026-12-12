# Ad incrementality on Criteo: A/B test analysis and uplift modeling

<!-- Motivation: written by me -->

{{SUMMARY}}

## Key findings

{{KEY_FINDINGS}}

## Data

{{DATA}}

## Approach

{{APPROACH}}

## Results

{{EXPERIMENT_TABLE}}

{{MODEL_TABLE}}

{{VISIT_RESULTS}}

![Qini curve](results/figures/qini_curve.png)

![Segment lift](results/figures/segment_lift.png)

## Decision

{{DECISION}}

## Limitations

{{LIMITATIONS}}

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
