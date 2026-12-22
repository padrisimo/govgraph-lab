"""Disk caches: same model + prompt/params -> same file, no second (paid) call."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from govgraph.llm.interfaces import Embedder, LLMClient


class CachedLLMClient(LLMClient):
    def __init__(self, inner: LLMClient, cache_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = cache_dir

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    def _key(
        self, messages: list[dict[str, str]], system: str | None, kwargs: dict[str, Any]
    ) -> str:
        payload = json.dumps(
            {"model_id": self.model_id, "system": system, "messages": messages, "kwargs": kwargs},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(
        self, messages: list[dict[str, str]], *, system: str | None = None, **kwargs: Any
    ) -> str:
        key = self._key(messages, system, kwargs)
        path = self._cache_dir / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.last_usage = data.get("usage") or {
                "input_tokens": 0,
                "output_tokens": 0,
                "cached": 1,
            }
            return str(data["response"])
        response = self._inner.complete(messages, system=system, **kwargs)
        usage = self._inner.last_usage or {"input_tokens": 0, "output_tokens": 0}
        self.last_usage = usage
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "response": response,
                    "model_id": self.model_id,
                    "system": system,
                    "messages": messages,
                    "kwargs": kwargs,
                    "usage": usage,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return response


class CachedEmbedder(Embedder):
    """Embedder wrapper that caches one vector per (model, text) on disk."""

    def __init__(self, inner: Embedder, cache_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = cache_dir

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def _path(self, text: str) -> Path:
        key = hashlib.sha256(f"{self.model_id}\n{text}".encode()).hexdigest()
        return self._cache_dir / f"{key}.json"

    def embed(self, texts: list[str]) -> list[list[float]]:
        cached: dict[str, list[float] | None] = {}
        for text in dict.fromkeys(texts):
            path = self._path(text)
            cached[text] = (
                json.loads(path.read_text(encoding="utf-8"))["vector"] if path.exists() else None
            )
        missing = [text for text, vector in cached.items() if vector is None]
        if missing:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            for text, vector in zip(missing, self._inner.embed(missing), strict=True):
                cached[text] = vector
                self._path(text).write_text(
                    json.dumps({"model_id": self.model_id, "vector": vector}), encoding="utf-8"
                )
        return [cached[text] for text in texts]  # type: ignore[misc]
