"""LLM extraction of Obligation / Role / Concept from selected EU AI Act articles.

Scope (Phase 2): Articles 6 and 8-15 plus Annex III points. Wrap the LLM client with
CachedLLMClient so re-runs hit the disk cache and cost nothing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from typing import Literal

from pydantic import BaseModel, ValidationError

from govgraph.ingest.chunkers import chunk_text
from govgraph.ingest.entity_resolution import normalize_name
from govgraph.ingest.extraction_schemas import (
    ExtractedObligation,
    ExtractedObligationRecord,
    ExtractionResult,
)
from govgraph.ingest.models import AIActDocument
from govgraph.llm.interfaces import LLMClient

EXTRACT_ARTICLE_NUMBERS = {6, 8, 9, 10, 11, 12, 13, 14, 15}
PROMPT_VERSION = "p2-extract-v1"
SOURCE_DOCUMENT = "eu_ai_act_2024_1689_en.html"

SYSTEM_PROMPT = """You extract legal obligations from the EU AI Act (Regulation (EU) 2024/1689).
Return ONLY a JSON object matching this JSON Schema (no markdown fences, no prose):
{schema}
Rules:
- One obligation per requirement sentence; keep `text` faithful to the source (quote or close
  paraphrase, in English).
- `modality`: MUST when the source uses "shall"/"must"; SHOULD when it uses "should".
- `subject_role`: actor the requirement applies to, lowercase singular (e.g. provider, deployer,
  importer, notified body).
- `condition`: explicit condition if present, else null.
- `concepts`: 0-4 short lowercase topic labels (e.g. "human oversight", "risk management").
- Do NOT invent obligations. If the text has no obligation, return {"obligations": []}."""


class SourceUnit(BaseModel):
    source_type: Literal["Article", "AnnexPoint"]
    source_key: str
    chunk_id: str
    label: str
    text: str


def system_prompt() -> str:
    schema = json.dumps(ExtractionResult.model_json_schema(), separators=(",", ":"))
    return SYSTEM_PROMPT.replace("{schema}", schema)


def parse_extraction(raw: str) -> ExtractionResult:
    text = raw.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return ExtractionResult.model_validate_json(text)


def obligation_id(source_type: str, source_key: str, text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha1(f"{source_type}:{source_key}:{normalized}".encode()).hexdigest()[:16]


def run_id_for(model_id: str, source_document: str = SOURCE_DOCUMENT) -> str:
    payload = f"{model_id}|{PROMPT_VERSION}|{source_document}"
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def iter_units(doc: AIActDocument, max_chars: int = 1500) -> Iterator[SourceUnit]:
    for article in doc.articles:
        if article.number not in EXTRACT_ARTICLE_NUMBERS:
            continue
        for index, chunk in enumerate(chunk_text(article.text, max_chars)):
            yield SourceUnit(
                source_type="Article",
                source_key=str(article.number),
                chunk_id=f"art{article.number}:c{index}",
                label=f"Article {article.number} — {article.title}",
                text=chunk,
            )
    for point in doc.annex_points:
        for index, chunk in enumerate(chunk_text(point.title, max_chars)):
            yield SourceUnit(
                source_type="AnnexPoint",
                source_key=f"{point.annex}-{point.number}",
                chunk_id=f"anx{point.annex}-p{point.number}:c{index}",
                label=f"Annex {point.annex}, point {point.number}",
                text=chunk,
            )


def extract_chunk(llm: LLMClient, label: str, chunk: str) -> list[ExtractedObligation]:
    system = system_prompt()
    messages = [{"role": "user", "content": f"{label}\n\n{chunk}"}]
    raw = llm.complete(messages, system=system, max_tokens=2000, temperature=0.0)
    try:
        return parse_extraction(raw).obligations
    except (ValidationError, ValueError) as exc:
        repair = messages + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": f"Your previous answer was invalid ({exc}). "
                "Return ONLY valid JSON matching the schema.",
            },
        ]
        raw = llm.complete(repair, system=system, max_tokens=2000, temperature=0.0)
        return parse_extraction(raw).obligations


def extract_document(
    llm: LLMClient, doc: AIActDocument, max_chars: int = 1500
) -> list[ExtractedObligationRecord]:
    run_id = run_id_for(llm.model_id)
    records: list[ExtractedObligationRecord] = []
    for unit in iter_units(doc, max_chars):
        for extracted in extract_chunk(llm, unit.label, unit.text):
            role = normalize_name(extracted.subject_role, kind="role")
            concepts = [normalize_name(c, kind="concept") for c in extracted.concepts]
            records.append(
                ExtractedObligationRecord(
                    id=obligation_id(unit.source_type, unit.source_key, extracted.text),
                    source_type=unit.source_type,
                    source_key=unit.source_key,
                    chunk_id=unit.chunk_id,
                    text=extracted.text,
                    modality=extracted.modality,
                    subject_role=extracted.subject_role,
                    normalized_role=role,
                    condition=extracted.condition,
                    concepts=extracted.concepts,
                    normalized_concepts=concepts,
                    source_document=SOURCE_DOCUMENT,
                    run_id=run_id,
                    model_id=llm.model_id,
                )
            )
    return records
