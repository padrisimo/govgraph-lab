"""Pydantic models for the Phase 8 governance copilot."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Route = Literal["regulatory", "structured", "decision", "gap", "write_request"]


class AgentSource(BaseModel):
    kind: str
    id: str
    article: int | None = None
    text: str
    score: float = 0.0
    injection_flagged: bool = False

    def label(self) -> str:
        if self.article is not None:
            return f"Art. {self.article}"
        return f"{self.kind} {self.id}"


class ToolResult(BaseModel):
    sources: list[AgentSource] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


class RouterDecision(BaseModel):
    route: Route
    reason: str = ""


class TraceStep(BaseModel):
    node: str
    latency_ms: float
    model_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class AgentAnswer(BaseModel):
    thread_id: str
    question: str
    answer: str = ""
    route: Route | None = None
    citations: list[str] = Field(default_factory=list)
    grounded: bool = True
    blocked: bool = False
    guardrail_reasons: list[str] = Field(default_factory=list)
    sources: list[AgentSource] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    interrupted: bool = False
    pending_action: dict[str, Any] | None = None
    error: str | None = None
