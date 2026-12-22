import json

import boto3
from botocore.config import Config

from govgraph.config import get_settings
from govgraph.llm.interfaces import Embedder, LLMClient


class BedrockLLMClient(LLMClient):
    """Bedrock Converse API client for chat completion."""

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
        profile: str | None = None,
        **kwargs,
    ) -> None:
        settings = get_settings()
        self._model_id = model_id or settings.bedrock_llm_model_id
        if not self._model_id:
            raise ValueError("BEDROCK_LLM_MODEL_ID not set in env/config")
        session = boto3.Session(
            profile_name=profile or settings.aws_profile,
            region_name=region or settings.aws_region,
        )
        self._client = session.client(
            "bedrock-runtime",
            config=Config(read_timeout=60, connect_timeout=10, retries={"max_attempts": 3}),
        )

    @property
    def model_id(self) -> str:
        return str(self._model_id)

    def _request(self, messages: list[dict[str, str]], system: str | None, kwargs: dict) -> dict:
        request: dict = {
            "modelId": self._model_id,
            "messages": [
                {"role": m["role"], "content": [{"text": m["content"]}]} for m in messages
            ],
            "inferenceConfig": {
                "maxTokens": kwargs.get("max_tokens", 1024),
                "temperature": kwargs.get("temperature", 0.0),
                "topP": kwargs.get("top_p", 1.0),
            },
        }
        if system:
            request["system"] = [{"text": system}]
        return request

    def complete(
        self, messages: list[dict[str, str]], *, system: str | None = None, **kwargs
    ) -> str:
        response = self._client.converse(**self._request(messages, system, kwargs))
        usage = response.get("usage", {})
        self.last_usage = {
            "input_tokens": int(usage.get("inputTokens", 0)),
            "output_tokens": int(usage.get("outputTokens", 0)),
        }
        return response["output"]["message"]["content"][0]["text"]

    def complete_stream(
        self, messages: list[dict[str, str]], *, system: str | None = None, **kwargs
    ):
        stream = self._client.converse_stream(**self._request(messages, system, kwargs))
        for event in stream["stream"]:
            if "contentBlockDelta" in event:
                yield event["contentBlockDelta"]["delta"]["text"]


class BedrockEmbedder(Embedder):
    """Bedrock Titan Text Embeddings V2 embedder via InvokeModel."""

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
        profile: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        settings = get_settings()
        self._model_id = model_id or settings.bedrock_embed_model_id
        if not self._model_id:
            raise ValueError("BEDROCK_EMBED_MODEL_ID not set in env/config")
        self._dimensions = dimensions
        session = boto3.Session(
            profile_name=profile or settings.aws_profile,
            region_name=region or settings.aws_region,
        )
        self._client = session.client(
            "bedrock-runtime",
            config=Config(read_timeout=30, connect_timeout=10, retries={"max_attempts": 3}),
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            body = {"inputText": text}
            if self._dimensions:
                body["dimensions"] = self._dimensions
            response = self._client.invoke_model(
                modelId=self._model_id,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )
            result = json.loads(response["body"].read())
            vectors.append(result["embedding"])
        return vectors

    @property
    def dimension(self) -> int:
        # Titan V2 default is 1024; can be reduced via dimensions parameter
        return self._dimensions or 1024

    @property
    def model_id(self) -> str:
        return str(self._model_id)
