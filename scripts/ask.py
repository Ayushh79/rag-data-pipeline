"""Interactive question-answering loop over the corpus (handy for a live demo).

Usage (from repo root):
    PYTHONPATH=src python scripts/ask.py

Loads the embedding model and DB connection once, then answers questions in a
loop until you type 'exit'.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import db  # noqa: E402
from rag.config import load_config  # noqa: E402
from rag.embed import Embedder  # noqa: E402
from rag.generate import generate_answer  # noqa: E402
from rag.llm import build_llm  # noqa: E402
from rag.retrieve import search  # noqa: E402


def main() -> None:
    cfg = load_config()
    conn = db.connect(cfg.database_url())
    embedder = Embedder(
        model_name=cfg.embedding["model_name"],
        batch_size=int(cfg.embedding["batch_size"]),
        normalize=bool(cfg.embedding.get("normalize", True)),
    )
    llm = build_llm(cfg.llm)
    top_k = int(cfg.retrieval["top_k"])

    print("RAG demo. Ask a question (or 'exit').")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        results = search(conn, embedder.encode_one(question), top_k=top_k)
        answer = generate_answer(llm, question, results)
        print("\n" + answer.text)
        print("\nsources: " + ", ".join(
            f"{r.title or r.doc_id} ({r.similarity:.2f})" for r in results
        ))

    conn.close()


if __name__ == "__main__":
    main()
