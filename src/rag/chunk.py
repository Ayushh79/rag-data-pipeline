"""Chunking stage.

We use *sentence-aware, fixed-size chunks with overlap*:

* Split the document into sentences.
* Greedily pack sentences until adding the next one would exceed ``chunk_size``
  characters, then start a new chunk.
* Carry the last ``chunk_overlap`` characters of the previous chunk into the
  next one so context that straddles a boundary is not lost at retrieval time.
* Any single sentence longer than ``chunk_size`` is hard-split.

Why this strategy (and the tradeoffs) is explained in ``docs/architecture.md``.
This module is intentionally dependency-free so it is trivial to unit test.
"""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    # Split on paragraph breaks first, then on sentence boundaries within each.
    sentences: list[str] = []
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        for s in _SENTENCE_SPLIT.split(para):
            s = s.strip()
            if s:
                sentences.append(s)
    return sentences


def _hard_split(sentence: str, chunk_size: int) -> list[str]:
    return [sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size)]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for reporting only."""
    return max(1, round(len(text) / 4))


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """Return a list of overlapping text chunks.

    Args:
        text: cleaned document text.
        chunk_size: soft maximum chunk length in characters.
        chunk_overlap: characters of the previous chunk to prepend to the next.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    # Normalise sentence sizes so nothing exceeds chunk_size on its own.
    pieces: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) <= chunk_size:
            pieces.append(sentence)
        else:
            pieces.extend(_hard_split(sentence, chunk_size))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if current and len(candidate) > chunk_size:
            chunks.append(current)
            tail = current[-chunk_overlap:].lstrip() if chunk_overlap > 0 else ""
            current = f"{tail} {piece}".strip() if tail else piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks
