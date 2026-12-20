import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from govgraph.ingest.extract_obligations import (
    extract_chunk,
    extract_document,
    iter_units,
    parse_extraction,
)
from govgraph.ingest.parse_ai_act import parse_ai_act
from govgraph.llm import FakeLLMClient

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "eu_ai_act_2024_1689_en.html"

VALID_RESPONSE = json.dumps(
    {
        "obligations": [
            {
                "text": "Providers shall establish and document a quality management system.",
                "modality": "MUST",
                "subject_role": "Providers",
                "condition": None,
                "concepts": ["Quality Management", "technical documentation"],
            }
        ]
    }
)


class ScriptedLLM(FakeLLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(fixed_response="unused")
        self._responses = list(responses)
        self.calls = 0

    def complete(self, messages, *, system=None, **kwargs) -> str:
        self.calls += 1
        return self._responses.pop(0)


def test_parse_extraction_strips_markdown_fences() -> None:
    fenced = f"```json\n{VALID_RESPONSE}\n```"
    result = parse_extraction(fenced)
    assert len(result.obligations) == 1
    assert result.obligations[0].modality == "MUST"


def test_extract_chunk_repairs_invalid_json_once() -> None:
    llm = ScriptedLLM(["not json at all", VALID_RESPONSE])
    obligations = extract_chunk(llm, "Article 17", "Providers shall ...")
    assert llm.calls == 2
    assert len(obligations) == 1


def test_extract_chunk_raises_after_repeated_invalid_output() -> None:
    llm = ScriptedLLM(["bad", "still bad"])
    with pytest.raises((ValidationError, ValueError)):
        extract_chunk(llm, "Article 17", "Providers shall ...")


def test_iter_units_scope_excludes_other_articles() -> None:
    doc = parse_ai_act(RAW)
    units = list(iter_units(doc))
    article_keys = {u.source_key for u in units if u.source_type == "Article"}
    assert article_keys == {"6", "8", "9", "10", "11", "12", "13", "14", "15"}
    annex_keys = {u.source_key for u in units if u.source_type == "AnnexPoint"}
    assert annex_keys == {f"III-{i}" for i in range(1, 9)}
    assert all(u.chunk_id and u.text for u in units)


def test_extract_document_attaches_provenance_and_normalizes_entities() -> None:
    doc = parse_ai_act(RAW)
    llm = FakeLLMClient(fixed_response=VALID_RESPONSE, model_id="test-model")
    records = extract_document(llm, doc, max_chars=10_000)
    assert len(records) == len(list(iter_units(doc, max_chars=10_000)))

    rec = records[0]
    assert rec.modality == "MUST"
    assert rec.subject_role == "Providers"
    assert rec.normalized_role == "provider"
    assert rec.normalized_concepts == ["quality management", "technical documentation"]
    assert rec.model_id == "test-model"
    assert rec.source_document == "eu_ai_act_2024_1689_en.html"
    assert rec.run_id and rec.chunk_id and rec.source_key
    assert rec.id

    again = extract_document(llm, doc, max_chars=10_000)
    assert [r.id for r in again] == [r.id for r in records]
