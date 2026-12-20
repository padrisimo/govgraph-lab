"""Pydantic schemas for LLM extraction and the provenance-carrying records we persist."""

from typing import Literal

from pydantic import BaseModel, Field


class ExtractedObligation(BaseModel):
    text: str = Field(
        min_length=10,
        description="Faithful quote or close paraphrase of one requirement sentence",
    )
    modality: Literal["MUST", "SHOULD"] = Field(
        description="MUST when the source uses 'shall'/'must'; SHOULD when it uses 'should'"
    )
    subject_role: str = Field(
        description="Actor the requirement applies to, lowercase singular, e.g. 'provider'"
    )
    condition: str | None = Field(
        default=None, description="Explicit condition for the obligation, if any"
    )
    concepts: list[str] = Field(
        default_factory=list,
        description="0-4 short lowercase topic labels, e.g. 'human oversight'",
    )


class ExtractionResult(BaseModel):
    obligations: list[ExtractedObligation]


class ExtractedObligationRecord(BaseModel):
    """One extracted obligation with full provenance (what we merge into Neo4j)."""

    id: str
    source_type: Literal["Article", "AnnexPoint"]
    source_key: str  # article number as string, or annex point id "<annex>-<number>"
    chunk_id: str
    text: str
    modality: Literal["MUST", "SHOULD"]
    subject_role: str
    normalized_role: str
    condition: str | None = None
    concepts: list[str]
    normalized_concepts: list[str]
    source_document: str
    run_id: str
    model_id: str
