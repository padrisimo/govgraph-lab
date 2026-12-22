from abc import ABC, abstractmethod
from typing import Any


class LLMClient(ABC):
    """Minimal interface for chat completion. Implementations can be Bedrock, Ollama, fake, etc."""

    last_usage: dict[str, int] | None = None

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Model identifier used (also recorded as provenance)."""
        ...

    @abstractmethod
    def complete(
        self, messages: list[dict[str, str]], *, system: str | None = None, **kwargs: Any
    ) -> str:
        """Return the assistant's text response for the given conversation."""
        ...

    def complete_stream(
        self, messages: list[dict[str, str]], *, system: str | None = None, **kwargs: Any
    ):
        """Yield text chunks as they arrive (optional; default buffers and yields once)."""
        yield self.complete(messages, system=system, **kwargs)


class Embedder(ABC):
    """Minimal interface for text embeddings."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Embedding model identifier (also part of the disk-cache key)."""
        ...

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a list of embedding vectors, one per input text."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding dimension (e.g. 1024 for Titan V2 default)."""
        ...
