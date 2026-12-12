$ErrorActionPreference = 'Stop'
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $py -m src.data
& $py -m src.experiment
& $py -m src.uplift
& $py -m src.plotting
& $py -m src.notebooks
& (Join-Path $PSScriptRoot '.venv\Scripts\jupyter-nbconvert.exe') --to notebook --execute --inplace (Join-Path $PSScriptRoot 'notebooks\01_experiment.ipynb') (Join-Path $PSScriptRoot 'notebooks\02_uplift.ipynb')
& $py -m src.readme
& $py -m pytest -q
& $py -m src.summary
