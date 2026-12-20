"""Run the Phase 2 obligation extraction: parse -> LLM (cached) -> JSON -> Neo4j.

Run: uv run python -m govgraph.ingest.run_extraction   (or `make extract`)
"""

from __future__ import annotations

import json
from pathlib import Path

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.ingest.extract_obligations import extract_document
from govgraph.ingest.extraction_schemas import ExtractedObligationRecord
from govgraph.ingest.load_ai_act import RAW_HTML
from govgraph.ingest.load_obligations import count_obligations, load_obligations
from govgraph.ingest.models import AIActDocument
from govgraph.ingest.parse_ai_act import parse_ai_act
from govgraph.llm import BedrockLLMClient, CachedLLMClient, LLMClient

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "data" / "processed" / "obligations.json"
CACHE_DIR = ROOT / "data" / "cache" / "llm"


def run(llm: LLMClient, doc: AIActDocument, output: Path = OUTPUT) -> list[dict]:
    records = extract_document(llm, doc)
    rows = [r.model_dump() for r in records]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows


def load_json(path: Path = OUTPUT) -> list[ExtractedObligationRecord]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [ExtractedObligationRecord.model_validate(row) for row in rows]


_CLEAR_EXTRACTED = "MATCH (n) WHERE n:Obligation OR n:Role OR n:Concept DETACH DELETE n"


def main() -> None:
    doc = parse_ai_act(RAW_HTML)
    settings = get_settings()
    extract_model = settings.bedrock_extract_model_id or settings.bedrock_llm_model_id
    llm = CachedLLMClient(BedrockLLMClient(model_id=extract_model), CACHE_DIR)
    rows = run(llm, doc)
    print(f"extracted obligations: {len(rows)} (model {llm.model_id})")

    with get_driver() as driver:
        # Extracted layer is derived from the current prompt/model; replace it, keep Phase 1 nodes.
        driver.execute_query(_CLEAR_EXTRACTED, database_=settings.neo4j_database)
        load_obligations(
            driver,
            [ExtractedObligationRecord.model_validate(r) for r in rows],
            database=settings.neo4j_database,
        )
        counts = count_obligations(driver, database=settings.neo4j_database)
    for key, value in counts.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
