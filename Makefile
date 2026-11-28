PY := .venv/bin/python

.PHONY: install eda model all test

install:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

eda:
	$(PY) -m src.eda

model:
	$(PY) -m src.model

all: eda model

test:
	$(PY) -m pytest -q
