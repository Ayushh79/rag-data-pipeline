"""End-to-end CLI for the RAG data pipeline.

Commands:
    init-db              create the pgvector schema
    ingest [--prune]     ingest -> chunk -> embed -> store (idempotent);
                         --prune deletes docs no longer present in the corpus
    ask "question"       retrieve top-k and generate a grounded answer
    evaluate [--with-generation]   retrieval hit-rate / MRR over the eval set
    stats                row counts in the vector store

Run from the repo root, e.g.:
    python -m rag.pipeline ingest
    python -m rag.pipeline ask "How long is a day on Mars?"
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import db
from .config import Config, load_config
from .embed import Embedder
from .evaluate import evaluate, load_eval_set
from .generate import generate_answer
from .ingest import load_documents
from .llm import build_llm
from .retrieve import search
from .chunk import chunk_text
from .store import replace_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger("rag.pipeline")


def _connect(cfg: Config):
    conn = db.connect(cfg.database_url())
    db.ensure_schema(conn, cfg.embedding_dim)
    return conn


def cmd_init_db(cfg: Config, args) -> int:
    conn = _connect(cfg)
    conn.close()
    print("Schema ready.")
    return 0


def cmd_ingest(cfg: Config, args) -> int:
    conn = _connect(cfg)
    docs = load_documents(cfg.corpus_dir)

    # Idempotency: only embed docs that are new or whose content hash changed.
    to_process = [d for d in docs if not db.document_unchanged(conn, d.doc_id, d.content_hash)]
    skipped = len(docs) - len(to_process)
    logger.info("%d/%d documents need (re)embedding; %d unchanged.",
                len(to_process), len(docs), skipped)

    processed_chunks = 0
    if to_process:
        embedder = Embedder(
            model_name=cfg.embedding["model_name"],
            batch_size=int(cfg.embedding["batch_size"]),
            normalize=bool(cfg.embedding.get("normalize", True)),
        )
        if embedder.dim != cfg.embedding_dim:
            logger.warning(
                "Model dim %d != config/schema dim %d. Update config and recreate the "
                "chunks table.", embedder.dim, cfg.embedding_dim,
            )
        for doc in to_process:
            chunks = chunk_text(
                doc.text,
                chunk_size=int(cfg.chunking["chunk_size"]),
                chunk_overlap=int(cfg.chunking["chunk_overlap"]),
            )
            embeddings = embedder.encode(chunks)
            processed_chunks += replace_document(conn, doc, chunks, embeddings)

    if getattr(args, "prune", False):
        corpus_ids = {d.doc_id for d in docs}
        stale = db.existing_doc_ids(conn) - corpus_ids
        removed = db.delete_documents(conn, stale)
        if removed:
            logger.info("Pruned %d documents no longer in the corpus.", removed)

    stats = db.stats(conn)
    conn.close()
    print(
        f"Ingest complete. Processed {len(to_process)} docs "
        f"({processed_chunks} chunks), skipped {skipped}. "
        f"Store now holds {stats['documents']} docs / {stats['chunks']} chunks."
    )
    return 0


def cmd_ask(cfg: Config, args) -> int:
    conn = _connect(cfg)
    embedder = Embedder(
        model_name=cfg.embedding["model_name"],
        batch_size=int(cfg.embedding["batch_size"]),
        normalize=bool(cfg.embedding.get("normalize", True)),
    )
    q_emb = embedder.encode_one(args.question)
    results = search(conn, q_emb, top_k=int(cfg.retrieval["top_k"]))
    llm = build_llm(cfg.llm)
    answer = generate_answer(llm, args.question, results)
    conn.close()

    print("\n=== ANSWER ===")
    print(answer.text)
    print("\n=== SOURCES ===")
    for i, r in enumerate(results, start=1):
        print(f"[{i}] {r.title or r.doc_id}  (similarity={r.similarity:.3f}, chunk {r.chunk_index})")
    return 0


def cmd_evaluate(cfg: Config, args) -> int:
    conn = _connect(cfg)
    embedder = Embedder(
        model_name=cfg.embedding["model_name"],
        batch_size=int(cfg.embedding["batch_size"]),
        normalize=bool(cfg.embedding.get("normalize", True)),
    )
    eval_set = load_eval_set(cfg.eval["eval_set"])
    llm = build_llm(cfg.llm) if args.with_generation else None
    report = evaluate(
        conn,
        embedder,
        eval_set,
        top_k=int(cfg.eval.get("top_k", cfg.retrieval["top_k"])),
        llm=llm,
        with_generation=args.with_generation,
    )
    conn.close()

    print("\n=== RETRIEVAL EVALUATION ===")
    print(report.summary())
    threshold = float(cfg.eval.get("hit_rate_threshold", 0.0))
    if report.hit_rate < threshold:
        print(f"\nFAIL: hit-rate {report.hit_rate:.3f} < threshold {threshold:.3f}")
        return 1
    print(f"\nPASS: hit-rate {report.hit_rate:.3f} >= threshold {threshold:.3f}")
    return 0


def cmd_stats(cfg: Config, args) -> int:
    conn = _connect(cfg)
    s = db.stats(conn)
    conn.close()
    print(f"Documents: {s['documents']}")
    print(f"Chunks:    {s['chunks']}")
    print(f"Avg chunk tokens (est): {s['avg_chunk_tokens']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag", description="RAG data pipeline")
    p.add_argument("--config", default=None, help="Path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create the pgvector schema")

    p_ing = sub.add_parser("ingest", help="Ingest, chunk, embed, and store documents")
    p_ing.add_argument("--prune", action="store_true",
                       help="Delete documents no longer present in the corpus")

    p_ask = sub.add_parser("ask", help="Ask a question over the corpus")
    p_ask.add_argument("question", help="The question to answer")

    p_eval = sub.add_parser("evaluate", help="Evaluate retrieval quality")
    p_eval.add_argument("--with-generation", action="store_true",
                        help="Also generate answers and check expected substrings")

    sub.add_parser("stats", help="Show vector store statistics")
    return p


DISPATCH = {
    "init-db": cmd_init_db,
    "ingest": cmd_ingest,
    "ask": cmd_ask,
    "evaluate": cmd_evaluate,
    "stats": cmd_stats,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    return DISPATCH[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
