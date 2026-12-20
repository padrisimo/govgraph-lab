import json
from pathlib import Path

from govgraph.ingest.extract_obligations import EXTRACT_ARTICLE_NUMBERS, modality_from_text
from govgraph.ingest.parse_ai_act import parse_ai_act

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "eu_ai_act_2024_1689_en.html"
ARTIFACT = ROOT / "data" / "processed" / "obligations.json"
ALLOWED_ROLES = {"provider", "deployer", "commission", "notified body", "importer", "distributor"}


def test_extracted_obligations_artifact_is_grounded_and_in_scope() -> None:
    rows = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert len(rows) >= 30
    assert len({r["id"] for r in rows}) == len(rows)

    articles = {a.number: a.text for a in parse_ai_act(RAW).articles}
    for row in rows:
        assert row["source_type"] == "Article"
        number = int(row["source_key"])
        assert number in EXTRACT_ARTICLE_NUMBERS
        normalized_quote = " ".join(row["text"].lower().split())
        normalized_article = " ".join(articles[number].lower().split())
        assert normalized_quote in normalized_article, row["id"]
        assert row["modality"] == modality_from_text(row["text"])
        assert row["normalized_role"] in ALLOWED_ROLES
        assert row["source_document"] == "eu_ai_act_2024_1689_en.html"
        assert row["model_id"] and row["run_id"] and row["chunk_id"]
        assert row["normalized_concepts"] == [" ".join(c.lower().split()) for c in row["concepts"]]
