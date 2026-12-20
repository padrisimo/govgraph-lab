from pathlib import Path

from govgraph.llm import CachedLLMClient, FakeLLMClient


class CountingLLM(FakeLLMClient):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    def complete(self, messages, *, system=None, **kwargs) -> str:
        self.calls += 1
        return super().complete(messages, system=system, **kwargs)


def test_cache_hit_skips_inner_call(tmp_path: Path) -> None:
    inner = CountingLLM(fixed_response='{"ok": true}')
    cached = CachedLLMClient(inner, tmp_path)
    messages = [{"role": "user", "content": "extract this"}]

    first = cached.complete(messages, system="sys", max_tokens=100)
    second = cached.complete(messages, system="sys", max_tokens=100)
    assert first == second == '{"ok": true}'
    assert inner.calls == 1

    cached.complete(messages, system="sys", max_tokens=50)  # different kwargs -> miss
    assert inner.calls == 2
    other = [{"role": "user", "content": "something else"}]
    cached.complete(other, system="sys", max_tokens=100)
    assert inner.calls == 3


def test_cache_key_depends_on_model_id(tmp_path: Path) -> None:
    a = CountingLLM(fixed_response="a", model_id="model-a")
    b = CountingLLM(fixed_response="b", model_id="model-b")
    messages = [{"role": "user", "content": "same prompt"}]
    assert CachedLLMClient(a, tmp_path).complete(messages) == "a"
    assert CachedLLMClient(b, tmp_path).complete(messages) == "b"
    assert (a.calls, b.calls) == (1, 1)
