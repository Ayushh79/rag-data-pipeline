"""Load stage: write chunks + embeddings into pgvector, idempotently.

``replace_document`` upserts the ``documents`` row, deletes any existing chunks
for that document, and bulk-inserts the new chunks in a single transaction.
Callers should check :func:`rag.db.document_unchanged` *before* embedding so
unchanged documents are skipped entirely (no wasted embedding cost).
"""

from __future__ import annotations

import logging

import numpy as np
from psycopg2.extras import execute_values

from .chunk import estimate_tokens
from .ingest import Document

logger = logging.getLogger(__name__)


def replace_document(
    conn,
    doc: Document,
    chunk_texts: list[str],
    embeddings: np.ndarray,
) -> int:
    """Insert (or replace) all chunks for ``doc``. Returns the chunk count."""
    if len(chunk_texts) != len(embeddings):
        raise ValueError("chunk_texts and embeddings length mismatch")

    with conn:  # single transaction: all-or-nothing
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (doc_id, source_path, title, content_hash, num_chunks, updated_at)
                VALUES (%s, %s, %s, %s, %s, now())
                ON CONFLICT (doc_id) DO UPDATE SET
                    source_path  = EXCLUDED.source_path,
                    title        = EXCLUDED.title,
                    content_hash = EXCLUDED.content_hash,
                    num_chunks   = EXCLUDED.num_chunks,
                    updated_at   = now()
                """,
                (doc.doc_id, doc.source_path, doc.title, doc.content_hash, len(chunk_texts)),
            )
            cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc.doc_id,))

            rows = []
            for i, (text, emb) in enumerate(zip(chunk_texts, embeddings)):
                # emb is a numpy row; pgvector's registered adapter serialises it.
                rows.append(
                    (f"{doc.doc_id}::{i}", doc.doc_id, i, text, estimate_tokens(text), emb)
                )
            execute_values(
                cur,
                """
                INSERT INTO chunks (chunk_id, doc_id, chunk_index, content, token_count, embedding)
                VALUES %s
                """,
                rows,
                template="(%s, %s, %s, %s, %s, %s)",
            )
    logger.info("Stored %d chunks for %s", len(chunk_texts), doc.doc_id)
    return len(chunk_texts)
