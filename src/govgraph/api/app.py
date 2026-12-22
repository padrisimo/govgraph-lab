"""Phase 7: FastAPI scoring API with hash-chained audit trail and human review.

Run: uv run uvicorn govgraph.api.app:app --port 8000   (or `make api`)
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from govgraph.agent.models import AgentAnswer
from govgraph.audit.service import (
    ApplicantNotFoundError,
    DataPolicyError,
    DecisionNotFoundError,
    DecisionService,
    ModelVersionNotFoundError,
    ReviewConflictError,
)


class ScoreRequest(BaseModel):
    applicant_id: str = Field(min_length=1)
    model_version: str | None = Field(None, description="'v1', '1' or full model version id")


class FeatureValue(BaseModel):
    value: Any
    timestamp: str | None


class ReasonCode(BaseModel):
    feature: str
    label: str
    value: str
    contribution: float
    text: str


class DecisionRecord(BaseModel):
    decision_id: str
    applicant_id: str
    model_version: str
    score: float
    threshold: float
    review_margin: float
    model_outcome: str
    outcome: str
    routed_to_review: bool
    feature_snapshot: dict[str, FeatureValue]
    reason_codes: list[ReasonCode]


class ScoreResponse(DecisionRecord):
    recorded_at: str
    seq: int
    entry_hash: str
    graph_synced: bool


class ReviewRequest(BaseModel):
    reviewer: str = Field(min_length=1)
    action: Literal["approve", "override"]
    outcome: Literal["approved", "declined"] | None = None
    note: str | None = None

    @model_validator(mode="after")
    def check_override_outcome(self) -> ReviewRequest:
        if self.action == "override" and self.outcome is None:
            raise ValueError("override requires outcome 'approved' or 'declined'")
        return self


class ReviewResponse(BaseModel):
    decision_id: str
    reviewer: str
    action: str
    model_outcome: str
    outcome: str
    note: str | None
    recorded_at: str
    seq: int
    entry_hash: str
    graph_synced: bool


class ReviewRecord(BaseModel):
    seq: int
    recorded_at: str
    decision_id: str
    reviewer: str
    action: str
    model_outcome: str
    outcome: str
    note: str | None = None


class ChainEntry(BaseModel):
    seq: int
    kind: str
    recorded_at: str
    prev_hash: str
    entry_hash: str


class ChainVerification(BaseModel):
    ok: bool
    entries: int
    errors: list[str]
    first_bad_seq: int | None = None
    head_hash: str | None = None


class AuditResponse(BaseModel):
    decision_id: str
    decision: DecisionRecord
    recorded_at: str
    reviews: list[ReviewRecord]
    current_outcome: str
    review_status: str | None = None
    entries: list[ChainEntry]
    chain: ChainVerification


class PendingReview(BaseModel):
    decision_id: str
    applicant_id: str
    model_version: str
    score: float
    threshold: float
    review_margin: float
    model_outcome: str
    outcome: str
    routed_to_review: bool
    recorded_at: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    approval: dict[str, Any] | bool | str


def _default_agent():
    from neo4j import GraphDatabase

    from govgraph.agent.service import build_default_agent
    from govgraph.config import get_settings
    from govgraph.llm import BedrockEmbedder, BedrockLLMClient

    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_username, settings.neo4j_password)
    )
    return build_default_agent(
        llm=BedrockLLMClient(),
        embedder=BedrockEmbedder(),
        driver=driver,
        database=settings.neo4j_database,
    )


def create_app(service: DecisionService | None = None, agent=None) -> FastAPI:
    svc = service or DecisionService()
    agent_holder: dict[str, Any] = {"agent": agent}
    app = FastAPI(
        title="GovGraph scoring API",
        version="0.1.0",
        description="Educational credit-scoring API with audit trail and human review. "
        "Not legal advice.",
    )

    @app.post("/score", response_model=ScoreResponse, status_code=201)
    def score(request: ScoreRequest) -> dict[str, object]:
        try:
            return svc.score(request.applicant_id, request.model_version)
        except (ApplicantNotFoundError, ModelVersionNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DataPolicyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/review/queue", response_model=list[PendingReview])
    def review_queue() -> list[dict[str, object]]:
        return svc.pending_reviews()

    @app.post("/review/{decision_id}", response_model=ReviewResponse)
    def review(decision_id: str, request: ReviewRequest) -> dict[str, object]:
        try:
            return svc.review(
                decision_id,
                request.reviewer,
                request.action,
                outcome=request.outcome,
                note=request.note,
            )
        except DecisionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ReviewConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/audit/{decision_id}", response_model=AuditResponse)
    def audit(decision_id: str) -> dict[str, object]:
        try:
            return svc.audit(decision_id)
        except DecisionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _agent():
        if agent_holder["agent"] is None:
            agent_holder["agent"] = _default_agent()
        return agent_holder["agent"]

    @app.post("/ask", response_model=AgentAnswer)
    def ask(request: AskRequest):
        try:
            return _agent().ask(request.question, thread_id=request.thread_id)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Agent unavailable: {exc}") from exc

    @app.post("/ask/{thread_id}/resume", response_model=AgentAnswer)
    def resume(thread_id: str, request: ResumeRequest):
        try:
            return _agent().resume(thread_id, request.approval)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Resume failed: {exc}") from exc

    return app


app = create_app()
