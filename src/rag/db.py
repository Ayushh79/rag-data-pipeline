"""Postgres + pgvector access layer.

Two tables:
    documents(doc_id PK, source_path, title, content_hash, num_chunks, timestamps)
    chunks(chunk_id PK, doc_id FK, chunk_index, content, token_count, embedding vector)

``content_hash`` on ``documents`` is what makes re-runs idempotent: if a
document's cleaned content has not changed, we skip it and never re-embed.
"""

from __future__ import annotations

import logging

import psycopg2
from pgvector.psycopg2 import register_vector

logger = logging.getLogger(__name__)


def connect(dsn: str, ensure_extension: bool = True):
    """Open a connection and register the pgvector type adapter.

    ``register_vector`` needs the ``vector`` type to already exist, so we create
    the extension first (idempotent) before registering.
    """
    conn = psycopg2.connect(dsn)
    if ensure_extension:
        with conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def ensure_schema(conn, embedding_dim: int) -> None:
    """Create tables + indexes if they do not exist.

    The embedding column dimension is driven by config so it is the single
    source of truth. Changing the embedding model to a different dimension
    requires dropping/recreating the ``chunks`` table.
    """
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id        TEXT PRIMARY KEY,
                    source_path   TEXT NOT NULL,
                    title         TEXT,
                    content_hash  TEXT NOT NULL,
                    num_chunks    INT DEFAULT 0,
                    ingested_at   TIMESTAMPTZ DEFAULT now(),
                    updated_at    TIMESTAMPTZ DEFAULT now()
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id     TEXT PRIMARY KEY,
                    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index  INT NOT NULL,
                    content      TEXT NOT NULL,
                    token_count  INT,
                    embedding    vector({int(embedding_dim)}),
                    created_at   TIMESTAMPTZ DEFAULT now()
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)")
            # Approximate-nearest-neighbour index for cosine distance.
            # HNSW requires pgvector >= 0.5.0 (the pgvector/pgvector images ship it).
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                ON chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
    logger.info("Schema ensured (embedding dim=%s).", embedding_dim)


def document_unchanged(conn, doc_id: str, content_hash: str) -> bool:
    """True if the document exists with the same content hash (skip re-embed)."""
    with conn.cursor() as cur:
        cur.execute("SELECT content_hash FROM documents WHERE doc_id = %s", (doc_id,))
        row = cur.fetchone()
    return row is not None and row[0] == content_hash


def existing_doc_ids(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM documents")
        return {r[0] for r in cur.fetchall()}


def delete_documents(conn, doc_ids) -> int:
    doc_ids = list(doc_ids)
    if not doc_ids:
        return 0
    with conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE doc_id = ANY(%s)", (doc_ids,))
            return cur.rowcount


def stats(conn) -> dict:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM documents")
        n_docs = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM chunks")
        n_chunks = cur.fetchone()[0]
        cur.execute("SELECT coalesce(avg(token_count), 0) FROM chunks")
        avg_tokens = float(cur.fetchone()[0] or 0)
    return {"documents": n_docs, "chunks": n_chunks, "avg_chunk_tokens": round(avg_tokens, 1)}
