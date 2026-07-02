"""Configuration loading.

Design principle for a data pipeline: non-secret settings live in a committed
``config.yaml`` so a run is reproducible from the repo; secrets (DB password,
API keys) come only from the environment / a git-ignored ``.env`` file and are
NEVER read from a committed file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()  # loads a local .env if present; no-op otherwise
except Exception:  # python-dotenv is optional at runtime
    pass


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    raw: dict[str, Any]

    # --- convenience accessors -------------------------------------------
    @property
    def corpus_dir(self) -> Path:
        return (REPO_ROOT / self.raw["paths"]["corpus_dir"]).resolve()

    @property
    def embedding(self) -> dict[str, Any]:
        return self.raw["embedding"]

    @property
    def chunking(self) -> dict[str, Any]:
        return self.raw["chunking"]

    @property
    def retrieval(self) -> dict[str, Any]:
        return self.raw["retrieval"]

    @property
    def llm(self) -> dict[str, Any]:
        return self.raw["llm"]

    @property
    def eval(self) -> dict[str, Any]:
        return self.raw["eval"]

    @property
    def embedding_dim(self) -> int:
        return int(self.embedding["dim"])

    # --- secrets / connection --------------------------------------------
    def database_url(self) -> str:
        """Return a libpq connection string.

        Priority:
          1. ``DATABASE_URL`` env var (single source of truth if set)
          2. assemble from config host/port/dbname/user + ``PGPASSWORD`` env
        The password is only ever read from the environment.
        """
        env_url = os.getenv("DATABASE_URL")
        if env_url:
            return env_url
        db = self.raw["database"]
        password = os.getenv("PGPASSWORD", "")
        auth = db["user"] + (f":{password}" if password else "")
        return f"postgresql://{auth}@{db['host']}:{db['port']}/{db['dbname']}"

    def get_secret(self, env_name: str) -> str | None:
        return os.getenv(env_name)


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load config.yaml from an explicit path, $RAG_CONFIG, or the repo root."""
    if path is None:
        path = os.getenv("RAG_CONFIG", REPO_ROOT / "config.yaml")
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw)
