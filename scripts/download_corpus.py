"""Optional: download a larger, real corpus for scale testing.

Fetches the SQuAD dataset (Wikipedia paragraphs) via the Hugging Face
``datasets`` library and writes one Markdown file per article title into
``data/downloaded/``. That directory is git-ignored, so this data never lands
in the repo.

Requires network access and: ``pip install datasets``
Usage:
    python scripts/download_corpus.py --limit-articles 50

Then point config.yaml's ``paths.corpus_dir`` at ``data/downloaded`` (or copy
files into ``data/corpus``) and re-run the pipeline. The idempotency check means
only the new documents get embedded.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "downloaded"


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return slug or "untitled"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SQuAD contexts as a corpus")
    parser.add_argument("--limit-articles", type=int, default=50,
                        help="Number of distinct article titles to export")
    parser.add_argument("--split", default="validation",
                        help="SQuAD split to pull from (train/validation)")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install the datasets library first: pip install datasets")

    print(f"Loading SQuAD ({args.split}) ...")
    ds = load_dataset("squad", split=args.split)

    # Group unique contexts under each article title.
    by_title: dict[str, list[str]] = {}
    for row in ds:
        title = row["title"].replace("_", " ")
        contexts = by_title.setdefault(title, [])
        if row["context"] not in contexts:
            contexts.append(row["context"])
        if len(by_title) >= args.limit_articles and title not in by_title:
            break

    titles = list(by_title)[: args.limit_articles]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for title in titles:
        body = "\n\n".join(by_title[title])
        path = OUT_DIR / f"{slugify(title)}.md"
        path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")

    print(f"Wrote {len(titles)} articles to {OUT_DIR}")
    print("Point config.yaml paths.corpus_dir at data/downloaded, then run: "
          "python -m rag.pipeline ingest")


if __name__ == "__main__":
    main()
