from govgraph.llm.interfaces import Embedder, LLMClient


class FakeLLMClient(LLMClient):
    """Deterministic fake LLM for unit tests; returns fixed response or echoes last user message."""

    def __init__(self, fixed_response: str | None = None) -> None:
        self._fixed = fixed_response or "fake response"

    def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        # Echo last user message if no fixed response, so tests can assert on input
        if self._fixed == "fake response":
            for m in reversed(messages):
                if m["role"] == "user":
                    return f"echo: {m['content']}"
        return self._fixed

    def complete_stream(self, messages: list[dict[str, str]], **kwargs):
        yield self.complete(messages, **kwargs)


class FakeEmbedder(Embedder):
    """Deterministic fake embedder. Returns a constant vector of the configured dimension."""

    def __init__(self, dimension: int = 8) -> None:
        self._dim = dimension
        self._vec = [0.1] * dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec for _ in texts]

    @property
    def dimension(self) -> int:
        return self._dim
