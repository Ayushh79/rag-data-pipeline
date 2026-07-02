"""Embedding stage.

Wraps a local ``sentence-transformers`` model. Treated as a pipeline step:
batched encoding, normalisation (so cosine == dot product), and retry with
backoff so a transient failure does not kill a long run.

Default model: ``sentence-transformers/all-MiniLM-L6-v2`` -- 384 dimensions,
runs on CPU, ~80 MB, $0 to run. Swap the model in ``config.yaml`` (remember to
update ``embedding.dim`` and recreate the ``chunks`` table if the dimension
changes).
"""

from __future__ import annotations

import logging
import time

import numpy as np

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize: bool = True,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], max_retries: int = 3) -> np.ndarray:
        """Return an (n, dim) float32 array of embeddings for ``texts``."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        attempt = 0
        while True:
            try:
                emb = self.model.encode(
                    texts,
                    batch_size=self.batch_size,
                    normalize_embeddings=self.normalize,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                return np.asarray(emb, dtype=np.float32)
            except Exception as exc:  # noqa: BLE001 - retry any transient failure
                attempt += 1
                if attempt > max_retries:
                    logger.error("Embedding failed after %d attempts: %s", max_retries, exc)
                    raise
                backoff = 2 ** attempt
                logger.warning(
                    "Embedding error (attempt %d/%d): %s -- retrying in %ds",
                    attempt, max_retries, exc, backoff,
                )
                time.sleep(backoff)

    def encode_one(self, text: str) -> np.ndarray:
        """Convenience for a single query string -> (dim,) array."""
        return self.encode([text])[0]
