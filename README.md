# RAG data pipeline (pgvector + sentence-transformers + Airflow)

A reproducible **data-engineering pipeline for retrieval-augmented generation**.
It ingests documents, chunks and embeds them, loads the vectors into Postgres
(pgvector), and serves top-k semantic retrieval plus grounded, source-cited
answers over that corpus. It is built the way a data engineer would build it:
idempotent, orchestrated, and measured with an evaluation gate. The LLM is one
component in the system, not the point of it.

This is a **RAG data pipeline, not a chatbot.** The value is the pipeline, the
data quality, and retrieval reliability.

## Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Indexing pipeline (batch, orchestrated by Airflow)"]
        A[Raw documents<br/>md / txt / pdf / html] --> B[Ingest &amp; clean<br/>ingest.py]
        B --> C[Chunk<br/>chunk.py]
        C --> D[Embed<br/>sentence-transformers<br/>embed.py]
        D --> E[(pgvector<br/>documents + chunks)]
    end

    subgraph ONLINE["Query path (per request)"]
        Q[User question] --> QE[Embed query]
        QE --> R[Top-k similarity search<br/>retrieve.py]
        E --> R
        R --> P[Build grounded prompt<br/>generate.py]
        P --> L[LLM<br/>extractive / ollama / openai / anthropic]
        L --> ANS[Grounded answer + sources]
    end

    subgraph QUALITY["Quality loop"]
        EVALSET[Eval set<br/>question -> expected source] --> EV[hit@k / MRR<br/>evaluate.py]
        E --> EV
        EV --> GATE{hit-rate ><br/>threshold?}
    end
```

A deeper explanation of every concept and component lives in
[`docs/architecture.md`](docs/architecture.md). The production and monitoring
reasoning is in [`docs/productionization.md`](docs/productionization.md).

## Concepts demonstrated

- **RAG architecture**: ingest, chunk, embed, store, retrieve, generate, as
  discrete, testable pipeline stages.
- **Embeddings**: text mapped to 384-dimensional vectors with a local
  sentence-transformers model; batched with retry/backoff.
- **Vector search**: cosine similarity in pgvector, accelerated with an HNSW
  approximate-nearest-neighbour index.
- **Chunking**: sentence-aware fixed-size chunking with overlap, and the
  tradeoffs behind those numbers.
- **Retrieval evaluation**: hit@k and MRR against a labelled eval set, wired into
  a quality gate that fails the pipeline on regression.
- **Grounded generation**: retrieved context is composed into a prompt that
  constrains the model to answer from sources and cite them.
- **Reproducibility**: config-driven, idempotent re-embedding via content hashing,
  incremental updates, and Airflow orchestration.

## Quickstart

Requires Docker (for Postgres) and Python 3.10+. Everything below runs locally at
zero cost with the default `extractive` answerer.

```bash
# 1. Start Postgres + pgvector
docker compose up -d

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Point the code at the database (secrets stay in .env, never committed)
cp .env.example .env               # defaults match docker-compose.yml

# 4. Create the schema
export PYTHONPATH=src
python -m rag.pipeline init-db

# 5. Ingest -> chunk -> embed -> store (idempotent; re-running skips unchanged docs)
python -m rag.pipeline ingest

# 6. Ask a question over the corpus
python -m rag.pipeline ask "How many planets are in the solar system?"

# 7. Measure retrieval quality
python -m rag.pipeline evaluate
```

The first `ingest` or `ask` downloads the embedding model (~80 MB) once and
caches it locally. A `Makefile` wraps all of these (`make db-up`, `make init`,
`make ingest`, `make ask q="..."`, `make eval`, `make stats`, `make test`).

For a live demo, `python scripts/ask.py` opens an interactive REPL that loads the
model and database connection once and loops on questions.

## Commands

| Command | What it does |
| --- | --- |
| `python -m rag.pipeline init-db` | Create the `documents` and `chunks` tables and the HNSW index |
| `python -m rag.pipeline ingest` | Ingest, chunk, embed, and store; skips unchanged documents |
| `python -m rag.pipeline ingest --prune` | Same, and remove chunks for documents dropped from the corpus |
| `python -m rag.pipeline ask "question"` | Retrieve top-k chunks and generate a grounded answer |
| `python -m rag.pipeline evaluate` | Compute hit@k and MRR against the eval set |
| `python -m rag.pipeline evaluate --with-generation` | Also check generated answers contain expected facts |
| `python -m rag.pipeline stats` | Show document and chunk counts in the store |

## Choosing the LLM provider

The generation step is pluggable via `llm.provider` in `config.yaml`:

- **`extractive`** (default): no LLM, no API key, no cost. Returns the most
  relevant retrieved sentences. This keeps retrieval and evaluation runnable
  standalone and doubles as a fallback when no model is available.
- **`ollama`**: a local model (e.g. `llama3.2`) via [Ollama](https://ollama.com).
  Free after a one-time model download (~2 GB). Set `llm.model` and make sure
  Ollama is running.
- **`openai`** / **`anthropic`**: hosted APIs. Set the provider, set `llm.model`,
  and put the key in `.env` (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`). These bill
  per token.

## Cost notes

The default path is **$0**: local embedding model plus local Postgres. Retrieval
and evaluation never call a paid API, so the data-engineering core runs free.

- Embedding model (all-MiniLM-L6-v2): free, runs on CPU, ~80 MB downloaded once.
- Postgres + pgvector: free, runs in Docker.
- Ollama generation: free, ~2 GB model downloaded once, runs locally.
- Hosted generation (OpenAI / Anthropic): billed per token, and only the
  generation step calls out. Usage here is tiny (one short prompt per question).
  Check the provider's current pricing page for exact rates; I have deliberately
  not hard-coded numbers that would go stale.

## Repository layout

```
src/rag/            Pipeline package
  config.py         Config loading; secrets from env only
  ingest.py         Multi-format ingestion, cleaning, quarantine, content hashing
  chunk.py          Sentence-aware chunking with overlap
  embed.py          Batched sentence-transformers embeddings with retry
  db.py             Connection, schema, HNSW index, idempotency helpers
  store.py          Transactional upsert of documents + chunks
  retrieve.py       Top-k cosine similarity search
  llm.py            Pluggable LLM clients (extractive / ollama / openai / anthropic)
  generate.py       Grounded prompt construction and answer assembly
  evaluate.py       hit@k / MRR retrieval evaluation
  pipeline.py       CLI entry point (init-db, ingest, ask, evaluate, stats)
airflow/dags/       Airflow 3 DAG orchestrating the indexing pipeline + quality gate
data/corpus/        Sample corpus (6 astronomy documents)
eval/eval_set.yaml  Labelled questions -> expected source documents
scripts/            Interactive demo REPL and optional corpus downloader
tests/              Unit tests for chunking (no external services needed)
docs/               Architecture and productionization notes
config.yaml         Non-secret configuration (safe to commit)
docker-compose.yml  Postgres + pgvector
```

## What to commit, and what to keep out

**Commit and push** all of the following (it is what makes the project
reproducible and reviewable):

- All source under `src/`, the Airflow DAG, `scripts/`, and `tests/`.
- `config.yaml` (non-secret config), `.env.example`, `requirements.txt`,
  `pyproject.toml`, `Makefile`, `docker-compose.yml`, `setup.sql`.
- The sample corpus in `data/corpus/`, the eval set, and the `docs/`.

**Keep out** (already covered by `.gitignore`):

- `.env` and any real API keys or passwords. Secrets come from the environment,
  never the repo. This is the one thing that must never be committed.
- Downloaded model binaries and caches (`*.safetensors`, `*.bin`, `*.pt`).
- Any large or downloaded data (`data/downloaded/`), logs, and `airflow/logs/`.
- `__pycache__/` and virtual environments.

Before the first push, sanity-check with `git status` that no `.env` and no model
files are staged.

## Running the tests

The chunking logic has unit tests that need no database or model:

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -v
```

## What comes next

This README covers building and running the project. The conceptual walkthrough
(RAG fundamentals, embeddings, vector search, chunking tradeoffs, retrieval
evaluation, reproducibility) and the interview-prep drills are the next step,
handled in conversation once the project is in place.
