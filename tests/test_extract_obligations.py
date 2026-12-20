import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from govgraph.ingest.extract_obligations import (
    extract_chunk,
    extract_document,
    grounded_obligations,
    iter_units,
    modality_from_text,
    parse_extraction,
)
from govgraph.ingest.extraction_schemas import ExtractedObligation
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


class QuotingLLM(FakeLLMClient):
    """Quotes the first normative line of the user chunk verbatim (never invents)."""

    def complete(self, messages, *, system=None, **kwargs) -> str:
        for line in messages[-1]["content"].split("\n"):
            line = line.strip()
            if line and re.search(r"\b(shall|must|should)\b", line, re.IGNORECASE):
                return json.dumps(
                    {
                        "obligations": [
                            {
                                "text": line,
                                "modality": "MUST",
                                "subject_role": "Providers",
                                "condition": None,
                                "concepts": ["Risk Management"],
                            }
                        ]
                    }
                )
        return json.dumps({"obligations": []})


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


def test_grounded_obligations_drops_invented_paraphrases_and_permissions() -> None:
    source = "Providers shall register. They should review. They may delegate. They must log."
    obligations = [
        ExtractedObligation(
            text="Providers shall register.", modality="MUST", subject_role="provider"
        ),
        # Model mislabels modality; text says "should" -> corrected to SHOULD.
        ExtractedObligation(text="They should review.", modality="MUST", subject_role="provider"),
        # Permission ("may"), not an obligation -> dropped.
        ExtractedObligation(text="They may delegate.", modality="MUST", subject_role="provider"),
        # Paraphrase not present verbatim -> dropped.
        ExtractedObligation(
            text="Providers must keep records forever.", modality="MUST", subject_role="provider"
        ),
        ExtractedObligation(text="They must log.", modality="MUST", subject_role="provider"),
    ]
    kept = grounded_obligations(source, obligations)
    assert [(k.text, k.modality) for k in kept] == [
        ("Providers shall register.", "MUST"),
        ("They should review.", "SHOULD"),
        ("They must log.", "MUST"),
    ]


def test_grounding_ignores_whitespace_and_typographic_quotes() -> None:
    source = "the \u2018stop\u2019 button shall  be provided"
    ob = ExtractedObligation(
        text="the 'stop' button shall be provided", modality="MUST", subject_role="provider"
    )
    assert grounded_obligations(source, [ob])[0].text == ob.text


def test_iter_units_scope_excludes_other_articles_and_descriptive_annex_points() -> None:
    doc = parse_ai_act(RAW)
    units = list(iter_units(doc))
    article_keys = {u.source_key for u in units if u.source_type == "Article"}
    assert article_keys == {"6", "8", "9", "10", "11", "12", "13", "14", "15"}
    assert all(u.source_type == "Article" for u in units)
    assert all(modality_from_text(u.text) for u in units)
    assert all(u.chunk_id and u.text for u in units)


def test_extract_document_keeps_grounded_obligations_with_provenance() -> None:
    doc = parse_ai_act(RAW)
    llm = QuotingLLM(model_id="test-model")
    records = extract_document(llm, doc, max_chars=10_000)
    assert len(records) > 0

    articles = {a.number: a for a in doc.articles}
    for rec in records:
        source = articles[int(rec.source_key)].text
        assert rec.text.lower() in " ".join(source.lower().split())
        assert rec.modality == modality_from_text(rec.text)

    rec = records[0]
    assert rec.subject_role == "Providers"
    assert rec.normalized_role == "provider"
    assert rec.normalized_concepts == ["risk management"]
    assert rec.model_id == "test-model"
    assert rec.source_document == "eu_ai_act_2024_1689_en.html"
    assert rec.run_id and rec.chunk_id and rec.source_key and rec.id

    again = extract_document(llm, doc, max_chars=10_000)
    assert [r.id for r in again] == [r.id for r in records]
