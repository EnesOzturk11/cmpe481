PY := .venv/bin/python

.PHONY: install eda model mlp diagnostics features all test

install:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

eda:
	$(PY) -m src.eda

model:
	$(PY) -m src.model

# mlp, diagnostics and features read reports/tables/chosen.csv, which model writes
mlp:
	$(PY) -m src.mlp

diagnostics:
	$(PY) -m src.diagnostics

features:
	$(PY) -m src.features

all: eda model mlp diagnostics features

test:
	$(PY) -m pytest -q
