"""Retrieval quality evaluation -- the data-engineering differentiator.

Given an eval set of ``{question, expected_doc_ids}`` we measure:

* hit@k -- fraction of questions where an expected document appears in the
  top-k retrieved chunks. "Did we retrieve the right source at all?"
* MRR   -- mean reciprocal rank of the first relevant document. Rewards
  ranking the right source higher.

Optionally (``with_generation=True``) we also generate an answer and check that
it contains an expected substring -- a cheap groundedness signal.

These metrics need no LLM (retrieval-only), so quality can be measured on every
pipeline run and used as a gate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .embed import Embedder
from .generate import generate_answer
from .llm import LLMClient
from .retrieve import search

logger = logging.getLogger(__name__)


@dataclass
class EvalReport:
    n: int
    hit_rate: float
    mrr: float
    answer_match_rate: float | None = None
    per_question: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Eval questions : {self.n}",
            f"Hit@k          : {self.hit_rate:.3f}",
            f"MRR            : {self.mrr:.3f}",
        ]
        if self.answer_match_rate is not None:
            lines.append(f"Answer match   : {self.answer_match_rate:.3f}")
        return "\n".join(lines)


def load_eval_set(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data.get("questions", data)


def evaluate(
    conn,
    embedder: Embedder,
    eval_set: list[dict],
    top_k: int = 4,
    llm: LLMClient | None = None,
    with_generation: bool = False,
) -> EvalReport:
    hits = 0
    reciprocal_ranks = 0.0
    answer_matches = 0
    answer_checked = 0
    per_question: list[dict] = []

    for item in eval_set:
        question = item["question"]
        expected = set(item.get("expected_doc_ids", []))

        q_emb = embedder.encode_one(question)
        results = search(conn, q_emb, top_k=top_k)
        retrieved_ids = [r.doc_id for r in results]

        rank = next((i for i, d in enumerate(retrieved_ids, start=1) if d in expected), None)
        hit = rank is not None
        hits += int(hit)
        reciprocal_ranks += (1.0 / rank) if rank else 0.0

        record = {
            "question": question,
            "expected_doc_ids": sorted(expected),
            "retrieved_doc_ids": retrieved_ids,
            "hit": hit,
            "rank": rank,
            "top_similarity": round(results[0].similarity, 3) if results else None,
        }

        if with_generation and llm is not None:
            ans = generate_answer(llm, question, results)
            record["answer"] = ans.text
            needle = item.get("answer_contains")
            if needle:
                answer_checked += 1
                match = needle.lower() in ans.text.lower()
                answer_matches += int(match)
                record["answer_match"] = match

        per_question.append(record)

    n = len(eval_set)
    return EvalReport(
        n=n,
        hit_rate=hits / n if n else 0.0,
        mrr=reciprocal_ranks / n if n else 0.0,
        answer_match_rate=(answer_matches / answer_checked) if answer_checked else None,
        per_question=per_question,
    )
