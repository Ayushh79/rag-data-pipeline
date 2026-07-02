"""Airflow 3 DAG that orchestrates the RAG data pipeline.

Stages:
    discover_documents  -> list corpus files (XCom-safe: paths only)
    process_documents   -> ingest + chunk + embed + store, idempotently
    run_evaluation      -> retrieval hit-rate / MRR over the eval set
    quality_gate        -> fail the run if hit-rate falls below the threshold

The heavy lifting lives in the ``rag`` package; the DAG just calls into it.
To run this, make the ``src`` directory importable on the Airflow workers, e.g.
in an Astronomer project add it to PYTHONPATH or ``pip install -e .`` the repo,
and install the project requirements in the Airflow image.

Because embeddings are large, we do NOT pass them through XCom. Each stage
reads/writes the shared Postgres store, which is the correct pattern for a
data pipeline (pass references, not payloads).
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pendulum
from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException

# Make the project's src/ importable regardless of where Airflow runs the DAG.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="rag_ingestion_pipeline",
    description="Ingest -> chunk -> embed -> store -> evaluate for the RAG corpus",
    schedule="@daily",          # re-run daily; idempotency makes this cheap
    start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["rag", "embeddings", "pgvector", "data-quality"],
)
def rag_ingestion_pipeline():

    @task
    def discover_documents() -> list[str]:
        from rag.config import load_config
        from rag.ingest import load_documents

        cfg = load_config()
        docs = load_documents(cfg.corpus_dir)
        return [d.source_path for d in docs]

    @task
    def process_documents(source_paths: list[str]) -> dict:
        """Idempotent ingest: only new/changed documents are embedded."""
        from rag import db
        from rag.chunk import chunk_text
        from rag.config import load_config
        from rag.embed import Embedder
        from rag.ingest import load_documents
        from rag.store import replace_document

        cfg = load_config()
        conn = db.connect(cfg.database_url())
        db.ensure_schema(conn, cfg.embedding_dim)

        docs = load_documents(cfg.corpus_dir)
        to_process = [
            d for d in docs if not db.document_unchanged(conn, d.doc_id, d.content_hash)
        ]

        chunks_written = 0
        if to_process:
            embedder = Embedder(
                model_name=cfg.embedding["model_name"],
                batch_size=int(cfg.embedding["batch_size"]),
                normalize=bool(cfg.embedding.get("normalize", True)),
            )
            for doc in to_process:
                pieces = chunk_text(
                    doc.text,
                    chunk_size=int(cfg.chunking["chunk_size"]),
                    chunk_overlap=int(cfg.chunking["chunk_overlap"]),
                )
                embeddings = embedder.encode(pieces)
                chunks_written += replace_document(conn, doc, pieces, embeddings)

        result = {
            "documents_seen": len(docs),
            "documents_processed": len(to_process),
            "chunks_written": chunks_written,
        }
        conn.close()
        return result

    @task
    def run_evaluation(process_result: dict) -> dict:
        from rag import db
        from rag.config import load_config
        from rag.embed import Embedder
        from rag.evaluate import evaluate, load_eval_set

        cfg = load_config()
        conn = db.connect(cfg.database_url())
        embedder = Embedder(
            model_name=cfg.embedding["model_name"],
            batch_size=int(cfg.embedding["batch_size"]),
            normalize=bool(cfg.embedding.get("normalize", True)),
        )
        report = evaluate(
            conn,
            embedder,
            load_eval_set(cfg.eval["eval_set"]),
            top_k=int(cfg.eval.get("top_k", cfg.retrieval["top_k"])),
        )
        conn.close()
        return {"hit_rate": report.hit_rate, "mrr": report.mrr, "n": report.n}

    @task
    def quality_gate(metrics: dict) -> None:
        from rag.config import load_config

        cfg = load_config()
        threshold = float(cfg.eval.get("hit_rate_threshold", 0.0))
        if metrics["hit_rate"] < threshold:
            raise AirflowFailException(
                f"Retrieval quality gate failed: hit-rate {metrics['hit_rate']:.3f} "
                f"< threshold {threshold:.3f}"
            )

    paths = discover_documents()
    processed = process_documents(paths)
    metrics = run_evaluation(processed)
    quality_gate(metrics)


dag = rag_ingestion_pipeline()
