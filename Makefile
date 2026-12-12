.PHONY: data experiment uplift test all
PYTHON ?= .venv/Scripts/python.exe
JUPYTER ?= .venv/Scripts/jupyter-nbconvert.exe
data:
	$(PYTHON) -m src.data
experiment: data
	$(PYTHON) -m src.experiment
uplift: experiment
	$(PYTHON) -m src.uplift
	$(PYTHON) -m src.plotting
test:
	$(PYTHON) -m pytest -q
all: uplift test
	$(PYTHON) -m src.notebooks
	$(JUPYTER) --to notebook --execute --inplace notebooks/01_experiment.ipynb notebooks/02_uplift.ipynb
	$(PYTHON) -m src.readme
	$(PYTHON) -m src.summary

