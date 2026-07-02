"""Pluggable LLM client.

The generator treats the LLM as *one swappable component* in the data system.
Four providers are supported, selected by ``llm.provider`` in config:

* ``extractive`` -- no LLM at all. Returns the top retrieved chunk(s). This is
  the zero-setup, zero-cost default so the whole pipeline (and retrieval
  evaluation) runs with nothing but Postgres + a local embedding model.
* ``ollama``     -- a local model served by Ollama (free, offline). Set
  ``llm.model`` to a pulled model, e.g. ``llama3.2``.
* ``openai``     -- OpenAI Chat Completions. Needs ``OPENAI_API_KEY`` in env.
* ``anthropic``  -- Anthropic Messages API. Needs ``ANTHROPIC_API_KEY`` in env.

API keys are read from the environment only, never from config files.
Cost note: local providers cost $0; hosted providers bill per token -- keep
usage tiny and check the provider's current pricing page.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request

logger = logging.getLogger(__name__)


class LLMClient:
    """Base interface: given a system instruction and a prompt, return text."""

    def complete(self, system: str, prompt: str) -> str:  # pragma: no cover
        raise NotImplementedError


class ExtractiveClient(LLMClient):
    """No-LLM fallback: stitch the retrieved context into a plain answer."""

    def __init__(self, top_n: int = 2) -> None:
        self.top_n = top_n

    def complete(self, system: str, prompt: str) -> str:
        # The prompt already contains the retrieved context; surface it directly.
        return (
            "[extractive mode -- no generative model configured]\n"
            "Most relevant retrieved context is shown below. Set llm.provider to "
            "'ollama', 'openai', or 'anthropic' in config.yaml for a synthesised answer.\n\n"
            + prompt.split("Question:")[0].strip()
        )


class OllamaClient(LLMClient):
    def __init__(self, model: str, url: str = "http://localhost:11434",
                 max_tokens: int = 512, temperature: float = 0.1) -> None:
        if not model:
            raise ValueError("llm.model must be set for the ollama provider (e.g. 'llama3.2')")
        self.model = model
        self.url = url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        req = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "").strip()


class OpenAIClient(LLMClient):
    def __init__(self, model: str, max_tokens: int = 512, temperature: float = 0.1) -> None:
        from openai import OpenAI  # lazy import

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set in the environment")
        if not model:
            raise ValueError("llm.model must be set for the openai provider")
        self.client = OpenAI()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


class AnthropicClient(LLMClient):
    def __init__(self, model: str, max_tokens: int = 512, temperature: float = 0.1) -> None:
        import anthropic  # lazy import

        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment")
        if not model:
            raise ValueError(
                "llm.model must be set for the anthropic provider "
                "(a current model id -- see docs.claude.com)"
            )
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, prompt: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        # Concatenate any text blocks in the response.
        return "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        ).strip()


def build_llm(llm_cfg: dict) -> LLMClient:
    """Factory that returns the configured client."""
    provider = (llm_cfg.get("provider") or "extractive").lower()
    model = llm_cfg.get("model", "")
    max_tokens = int(llm_cfg.get("max_tokens", 512))
    temperature = float(llm_cfg.get("temperature", 0.1))

    if provider == "extractive":
        return ExtractiveClient()
    if provider == "ollama":
        return OllamaClient(
            model=model,
            url=llm_cfg.get("ollama_url", "http://localhost:11434"),
            max_tokens=max_tokens,
            temperature=temperature,
        )
    if provider == "openai":
        return OpenAIClient(model=model, max_tokens=max_tokens, temperature=temperature)
    if provider == "anthropic":
        return AnthropicClient(model=model, max_tokens=max_tokens, temperature=temperature)
    raise ValueError(f"Unknown llm.provider: {provider!r}")
