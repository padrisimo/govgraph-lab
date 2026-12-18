import pytest
from pydantic import ValidationError

from govgraph.config import Settings


def test_defaults_do_not_need_env_file() -> None:
    settings = Settings(_env_file=None, neo4j_password="x")
    assert settings.neo4j_uri == "bolt://localhost:7687"
    assert settings.neo4j_username == "neo4j"
    assert settings.aws_region is None


def test_missing_neo4j_password_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
