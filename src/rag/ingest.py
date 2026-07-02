"""Ingestion stage: turn raw files into clean, hashed :class:`Document` records.

Supports .md / .txt natively; .pdf via ``pypdf`` and .html via
``beautifulsoup4`` if those optional libraries are installed. Each document
gets a stable ``doc_id`` (its path relative to the corpus, minus extension) and
a ``content_hash`` (sha256 of the cleaned text) used for idempotent re-runs.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

TEXT_EXTS = {".md", ".markdown", ".txt"}
PDF_EXTS = {".pdf"}
HTML_EXTS = {".html", ".htm"}
SUPPORTED_EXTS = TEXT_EXTS | PDF_EXTS | HTML_EXTS


@dataclass
class Document:
    doc_id: str
    source_path: str
    title: str
    text: str
    content_hash: str


def _clean_text(text: str) -> str:
    """Normalise whitespace and strip obvious boilerplate.

    Kept deliberately simple and deterministic so the content hash is stable.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)          # collapse runs of spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)        # collapse blank lines
    lines = [ln.strip() for ln in text.split("\n")]
    return "\n".join(lines).strip()


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "pypdf is required to ingest PDFs. Install it or remove PDFs from the corpus."
        ) from exc
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _read_html(path: Path) -> str:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "beautifulsoup4 is required to ingest HTML. Install it or remove HTML from the corpus."
        ) from exc
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def _extract_title(text: str, fallback: str) -> str:
    for line in text.split("\n"):
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:200]
    return fallback


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_document(path: Path, corpus_dir: Path) -> Document | None:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        return None
    try:
        if ext in TEXT_EXTS:
            raw = _read_text_file(path)
        elif ext in PDF_EXTS:
            raw = _read_pdf(path)
        else:
            raw = _read_html(path)
    except Exception as exc:  # quarantine unreadable files rather than crashing the run
        logger.error("Failed to read %s: %s (skipping)", path, exc)
        return None

    text = _clean_text(raw)
    if not text:
        logger.warning("Empty content after cleaning: %s (skipping)", path)
        return None

    rel = path.relative_to(corpus_dir).with_suffix("")
    doc_id = str(rel).replace("\\", "/")
    return Document(
        doc_id=doc_id,
        source_path=str(path),
        title=_extract_title(text, fallback=doc_id),
        text=text,
        content_hash=_hash(text),
    )


def load_documents(corpus_dir: Path) -> list[Document]:
    """Walk ``corpus_dir`` and return one :class:`Document` per readable file."""
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    docs: list[Document] = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.is_file():
            doc = load_document(path, corpus_dir)
            if doc is not None:
                docs.append(doc)
    logger.info("Ingested %d documents from %s", len(docs), corpus_dir)
    return docs
