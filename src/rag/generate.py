"""Generation stage: build a grounded prompt and call the LLM.

The core of RAG's quality is the *prompt construction*: we instruct the model
to answer only from the retrieved context, we lay that context out with numbered
source labels, and we ask for citations. This is what turns a raw LLM call into
a grounded, auditable answer.
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import LLMClient
from .retrieve import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question using ONLY the "
    "context provided. If the answer is not contained in the context, say you "
    "do not have enough information rather than guessing. Cite the sources you "
    "used with their [n] labels."
)


@dataclass
class Answer:
    text: str
    sources: list[RetrievedChunk]
    prompt: str


def build_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for i, chunk in enumerate(retrieved, start=1):
        label = chunk.title or chunk.doc_id
        blocks.append(f"[{i}] (source: {label})\n{chunk.content}")
    context = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"


def generate_answer(
    llm: LLMClient, question: str, retrieved: list[RetrievedChunk]
) -> Answer:
    prompt = build_prompt(question, retrieved)
    text = llm.complete(SYSTEM_PROMPT, prompt)
    return Answer(text=text, sources=retrieved, prompt=prompt)
