.PHONY: all test clean install help

PYTHON := .venv/bin/python
PIP := .venv/bin/pip

help:
	@echo "CS:GO Round Winner Prediction - Makefile"
	@echo "========================================"
	@echo "make install    - Install dependencies into venv"
	@echo "make test       - Run pytest suite"
	@echo "make all        - Run full analysis (data → features → train → eval)"
	@echo "make clean      - Remove outputs (figures, metrics, .pyc)"
	@echo "make help       - Show this help"

.venv:
	python -m venv .venv

install: .venv
	$(PIP) install -r requirements.txt

test: install
	$(PYTHON) -m pytest tests/ -v

all: clean install
	mkdir -p reports/figures
	cd /Users/enesozturk/Documents/GitHub/cmpe481 && $(PYTHON) -m src.train
	@echo ""
	@echo "=== Analysis Complete ==="
	@echo "Outputs:"
	@echo "  - Reports: docs/EDA.md, docs/report.md"
	@echo "  - Metrics: reports/metrics.json"
	@echo "  - Figures: reports/figures/*.png"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache 2>/dev/null || true
	rm -f reports/metrics.json 2>/dev/null || true
	rm -f reports/figures/*.png 2>/dev/null || true
