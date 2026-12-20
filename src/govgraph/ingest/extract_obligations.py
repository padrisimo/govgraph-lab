"""LLM extraction of Obligation / Role / Concept from selected EU AI Act articles.

Scope (Phase 2): Articles 6 and 8-15. Wrap the LLM client with CachedLLMClient so re-runs hit
the disk cache and cost nothing.

Grounding guard: the LLM must quote a contiguous span verbatim; anything that is not a literal
substring of the chunk (after whitespace/quote normalization) or that lacks shall/must/should is
discarded, and modality is derived from the quoted text, not trusted from the model. This keeps
invented "obligations" out of the graph (observed with small models on descriptive annex lists).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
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
PROMPT_VERSION = "p2-extract-v2"
SOURCE_DOCUMENT = "eu_ai_act_2024_1689_en.html"

SYSTEM_PROMPT = """You extract legal obligations from the EU AI Act (Regulation (EU) 2024/1689).
Return ONLY a JSON object matching this JSON Schema (no markdown fences, no prose):
{schema}
Rules:
- Extract only explicit normative sentences that use "shall", "must" or "should".
  Ignore descriptions, definitions, categories and permissions using "may".
- `text` MUST be copied verbatim from the source: one contiguous sentence or clause.
  Never paraphrase or add words that are not in the source.
- `modality`: "MUST" if the copied text uses "shall" or "must"; "SHOULD" if it uses "should".
- `subject_role`: actor addressed by the obligation, lowercase singular, from this list: provider,
  deployer, importer, distributor, authorised representative, notified body, market surveillance
  authority, national competent authority, Commission, Member State, law enforcement authority,
  education or vocational training provider, other. In Chapter III Section 2, duties phrased as
  "High-risk AI systems shall ..." are on the provider.
- `condition`: explicit condition if present, else null.
- `concepts`: 1-3 short lowercase topic labels (e.g. "human oversight", "risk management").
- Do NOT invent obligations. If there is no normative sentence, return {"obligations": []}."""

_NORMATIVE = re.compile(r"\b(shall|must|should)\b", re.IGNORECASE)
_SHALL_MUST = re.compile(r"\b(shall|must)\b", re.IGNORECASE)
_SHOULD = re.compile(r"\b(should)\b", re.IGNORECASE)
# Typographic variants normalized before substring checks (the Act uses curly quotes).
_MATCH_TRANSLATION = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)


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


def has_normative_language(text: str) -> bool:
    return bool(_NORMATIVE.search(text))


def modality_from_text(text: str) -> Literal["MUST", "SHOULD"] | None:
    if _SHALL_MUST.search(text):
        return "MUST"
    if _SHOULD.search(text):
        return "SHOULD"
    return None


def _normalize_for_match(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_MATCH_TRANSLATION)
    return " ".join(text.lower().split())


def is_verbatim(span: str, source: str) -> bool:
    normalized = _normalize_for_match(span)
    return bool(normalized) and normalized in _normalize_for_match(source)


def grounded_obligations(
    source: str, obligations: list[ExtractedObligation]
) -> list[ExtractedObligation]:
    """Keep only verbatim, normative obligations and set modality from the quoted text."""
    kept: list[ExtractedObligation] = []
    for obligation in obligations:
        modality = modality_from_text(obligation.text)
        if modality is None or not is_verbatim(obligation.text, source):
            continue
        kept.append(obligation.model_copy(update={"modality": modality}))
    return kept


def iter_units(doc: AIActDocument, max_chars: int = 1500) -> Iterator[SourceUnit]:
    for article in doc.articles:
        if article.number not in EXTRACT_ARTICLE_NUMBERS:
            continue
        for index, chunk in enumerate(chunk_text(article.text, max_chars)):
            if not has_normative_language(chunk):
                continue
            yield SourceUnit(
                source_type="Article",
                source_key=str(article.number),
                chunk_id=f"art{article.number}:c{index}",
                label=f"Article {article.number} — {article.title}",
                text=chunk,
            )
    # Annex III points are descriptive category labels (no shall/must/should), so they yield
    # no extraction units; the normative requirements live in the articles.
    for point in doc.annex_points:
        for index, chunk in enumerate(chunk_text(point.title, max_chars)):
            if not has_normative_language(chunk):
                continue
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
        extracted = grounded_obligations(unit.text, extract_chunk(llm, unit.label, unit.text))
        for obligation in extracted:
            role = normalize_name(obligation.subject_role, kind="role")
            concepts = [normalize_name(c, kind="concept") for c in obligation.concepts]
            records.append(
                ExtractedObligationRecord(
                    id=obligation_id(unit.source_type, unit.source_key, obligation.text),
                    source_type=unit.source_type,
                    source_key=unit.source_key,
                    chunk_id=unit.chunk_id,
                    text=obligation.text,
                    modality=obligation.modality,
                    subject_role=obligation.subject_role,
                    normalized_role=role,
                    condition=obligation.condition,
                    concepts=obligation.concepts,
                    normalized_concepts=concepts,
                    source_document=SOURCE_DOCUMENT,
                    run_id=run_id,
                    model_id=llm.model_id,
                )
            )
    return records
