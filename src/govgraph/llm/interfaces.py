from abc import ABC, abstractmethod
from typing import Any


class LLMClient(ABC):
    """Minimal interface for chat completion. Implementations can be Bedrock, Ollama, fake, etc."""

    @abstractmethod
    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Return the assistant's text response for the given conversation."""
        ...

    @abstractmethod
    def complete_stream(self, messages: list[dict[str, str]], **kwargs: Any):
        """Yield text chunks as they arrive (optional; default buffers and yields once)."""
        yield self.complete(messages, **kwargs)


class Embedder(ABC):
    """Minimal interface for text embeddings."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a list of embedding vectors, one per input text."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding dimension (e.g. 1024 for Titan V2 default)."""
        ...
