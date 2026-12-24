PYTHON ?= python

.PHONY: data select test lint run docker evals all

data:
	$(PYTHON) ingestion/data_checks.py
	$(PYTHON) ingestion/prepare_data.py

select:
	$(PYTHON) backend/feature_selection.py

test:
	$(PYTHON) -m pytest -m "not realdata"

lint:
	$(PYTHON) -m ruff check .

run:
	$(PYTHON) -m uvicorn backend.main:app --host 127.0.0.1 --port $${PORT:-7860}

docker:
	docker build -t verisurv .
	docker run --rm -p 7860:7860 --env-file .env verisurv

evals:
	$(PYTHON) evals/run_evals.py --adapter gemini

all: data select lint test
