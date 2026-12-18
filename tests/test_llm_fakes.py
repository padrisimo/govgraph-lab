from govgraph.llm import FakeLLMClient, FakeEmbedder


def test_fake_llm_echoes_last_user_message() -> None:
    client = FakeLLMClient()
    resp = client.complete([{"role": "user", "content": "hello"}])
    assert resp == "echo: hello"


def test_fake_llm_fixed_response() -> None:
    client = FakeLLMClient(fixed_response="fixed")
    resp = client.complete([{"role": "user", "content": "anything"}])
    assert resp == "fixed"


def test_fake_embedder_dimension_and_values() -> None:
    emb = FakeEmbedder(dimension=4)
    assert emb.dimension == 4
    vecs = emb.embed(["a", "b"])
    assert len(vecs) == 2
    assert all(len(v) == 4 for v in vecs)
    assert all(v == [0.1] * 4 for v in vecs)
