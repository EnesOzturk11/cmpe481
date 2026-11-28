PY := .venv/bin/python

.PHONY: install eda all test

install:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

eda:
	$(PY) -m src.eda

all: eda

test:
	$(PY) -m pytest -q
