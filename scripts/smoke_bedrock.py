#!/usr/bin/env python
"""Bedrock smoke test: one Converse call + one embedding."""

from govgraph.llm import BedrockEmbedder, BedrockLLMClient


def main() -> None:
    print("=== Bedrock Smoke Test ===")
    llm = BedrockLLMClient()
    emb = BedrockEmbedder()
    print(f"LLM model: {llm._model_id}")  # type: ignore[attr-defined]
    print(f"Embed model: {emb._model_id}")  # type: ignore[attr-defined]

    # Converse API call
    llm = BedrockLLMClient()
    prompt = "Reply with exactly: SMOKE_TEST_OK"
    completion = llm.complete([{"role": "user", "content": prompt}], max_tokens=16, temperature=0.0)
    print(f"\nCompletion: {completion.strip()}")

    # Embedding call
    embedder = BedrockEmbedder()
    vectors = embedder.embed(["smoke test"])
    dim = len(vectors[0])
    print(f"Embedding dimension: {dim}")
    print(f"First 5 values: {vectors[0][:5]}")

    print("\n=== SMOKE TEST PASSED ===")


if __name__ == "__main__":
    main()
