"""Disk cache wrapper for LLM calls: same model + prompt + params -> same file, no second call."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from govgraph.llm.interfaces import LLMClient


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
            return str(json.loads(path.read_text(encoding="utf-8"))["response"])
        response = self._inner.complete(messages, system=system, **kwargs)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "response": response,
                    "model_id": self.model_id,
                    "system": system,
                    "messages": messages,
                    "kwargs": kwargs,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return response
