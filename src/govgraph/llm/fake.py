from govgraph.llm.interfaces import Embedder, LLMClient


class FakeLLMClient(LLMClient):
    """Deterministic fake LLM for unit tests; returns fixed response or echoes last user message."""

    def __init__(self, fixed_response: str | None = None, model_id: str = "fake-model") -> None:
        self._fixed = fixed_response or "fake response"
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def complete(
        self, messages: list[dict[str, str]], *, system: str | None = None, **kwargs
    ) -> str:
        # Echo last user message if no fixed response, so tests can assert on input
        if self._fixed == "fake response":
            for m in reversed(messages):
                if m["role"] == "user":
                    return f"echo: {m['content']}"
        return self._fixed

    def complete_stream(
        self, messages: list[dict[str, str]], *, system: str | None = None, **kwargs
    ):
        yield self.complete(messages, system=system, **kwargs)


class FakeEmbedder(Embedder):
    """Deterministic fake embedder. Returns a constant vector of the configured dimension."""

    def __init__(self, dimension: int = 8, model_id: str = "fake-embed") -> None:
        self._dim = dimension
        self._vec = [0.1] * dimension
        self._model_id = model_id

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec for _ in texts]

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return self._model_id
