# Convenience wrapper. Requires: docker compose, a Python venv with requirements.
# Set PYTHONPATH=src so `python -m rag.pipeline ...` resolves the package.

export PYTHONPATH := src

.PHONY: help db-up db-down db-logs init ingest reingest ask eval stats test clean

help:
	@echo "make db-up      - start Postgres + pgvector (docker compose)"
	@echo "make db-down    - stop and remove the database container"
	@echo "make init       - create the vector schema"
	@echo "make ingest     - ingest -> chunk -> embed -> store (idempotent)"
	@echo "make reingest   - ingest with --prune (remove docs dropped from corpus)"
	@echo 'make ask q="..." - ask a question over the corpus'
	@echo "make eval       - run retrieval quality evaluation"
	@echo "make stats      - show vector store stats"
	@echo "make test       - run unit tests (no external services needed)"

db-up:
	docker compose up -d
	@echo "Waiting for Postgres to be healthy..."
	@sleep 5

db-down:
	docker compose down

db-logs:
	docker compose logs -f db

init:
	python -m rag.pipeline init-db

ingest:
	python -m rag.pipeline ingest

reingest:
	python -m rag.pipeline ingest --prune

ask:
	python -m rag.pipeline ask "$(q)"

eval:
	python -m rag.pipeline evaluate

stats:
	python -m rag.pipeline stats

test:
	python -m unittest discover -s tests -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
