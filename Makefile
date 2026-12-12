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
	$(PYTHON) -m src.summary

