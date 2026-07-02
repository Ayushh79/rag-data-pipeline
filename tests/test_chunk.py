"""Unit tests for chunking -- runnable offline with no DB or model.

    PYTHONPATH=src python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.chunk import chunk_text, split_sentences, estimate_tokens  # noqa: E402


class TestChunking(unittest.TestCase):
    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n  "), [])

    def test_short_text_is_single_chunk(self):
        text = "This is one short sentence. And a second one."
        chunks = chunk_text(text, chunk_size=800, chunk_overlap=120)
        self.assertEqual(len(chunks), 1)
        self.assertIn("short sentence", chunks[0])

    def test_chunks_respect_size_limit(self):
        # 60 short sentences -> must split into multiple chunks under the limit.
        text = " ".join(f"Sentence number {i} here." for i in range(60))
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            # Allow slack for the appended sentence that triggers the split.
            self.assertLessEqual(len(c), 200 + 60)

    def test_overlap_is_present_between_chunks(self):
        text = " ".join(f"Alpha beta gamma delta {i}." for i in range(40))
        chunks = chunk_text(text, chunk_size=150, chunk_overlap=50)
        self.assertGreater(len(chunks), 1)
        # The tail of chunk n should share text with the head of chunk n+1.
        tail = chunks[0][-30:]
        self.assertTrue(any(word in chunks[1] for word in tail.split()))

    def test_long_single_sentence_is_hard_split(self):
        text = "word " * 500  # one very long "sentence" with no terminators
        chunks = chunk_text(text.strip(), chunk_size=100, chunk_overlap=0)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 100)

    def test_overlap_must_be_smaller_than_size(self):
        with self.assertRaises(ValueError):
            chunk_text("some text", chunk_size=100, chunk_overlap=100)

    def test_split_sentences_basic(self):
        s = split_sentences("First. Second! Third?")
        self.assertEqual(s, ["First.", "Second!", "Third?"])

    def test_estimate_tokens_positive(self):
        self.assertGreaterEqual(estimate_tokens("hello world"), 1)


if __name__ == "__main__":
    unittest.main()
