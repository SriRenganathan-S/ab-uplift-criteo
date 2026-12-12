.PHONY: data experiment uplift test all
PYTHON ?= python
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
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_experiment.ipynb notebooks/02_uplift.ipynb
	$(PYTHON) -m src.readme
	$(PYTHON) -m src.summary

