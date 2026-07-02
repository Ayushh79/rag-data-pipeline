"""Retrieval stage: top-k semantic search.

pgvector's ``<=>`` operator is cosine distance. Because embeddings are
normalised at write time, ``similarity = 1 - distance`` is the cosine
similarity in roughly [0, 1] for related text. The HNSW index on the embedding
column makes this an approximate-nearest-neighbour lookup instead of a full
scan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    title: str | None
    source_path: str
    similarity: float


def search(conn, query_embedding: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.chunk_index, c.content,
                   d.title, d.source_path,
                   1 - (c.embedding <=> %s) AS similarity
            FROM chunks c
            JOIN documents d ON c.doc_id = d.doc_id
            ORDER BY c.embedding <=> %s
            LIMIT %s
            """,
            (query_embedding, query_embedding, top_k),
        )
        rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=r[0],
            doc_id=r[1],
            chunk_index=r[2],
            content=r[3],
            title=r[4],
            source_path=r[5],
            similarity=float(r[6]),
        )
        for r in rows
    ]
