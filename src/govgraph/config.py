from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str
    neo4j_database: str = "neo4j"

    aws_region: str | None = None
    aws_profile: str | None = None
    bedrock_llm_model_id: str | None = None
    bedrock_extract_model_id: str | None = None
    bedrock_embed_model_id: str | None = None
    # Optional managed Bedrock Guardrail; local deterministic guardrail is always applied.
    bedrock_guardrail_id: str | None = None
    bedrock_guardrail_version: str = "DRAFT"


@lru_cache
def get_settings() -> Settings:
    return Settings()
