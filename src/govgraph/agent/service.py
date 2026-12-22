"""High-level wrapper around the Phase 8 LangGraph copilot."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from neo4j import Driver

from govgraph.agent.graph import build_graph
from govgraph.agent.guardrails import Guardrail, build_guardrail
from govgraph.agent.models import AgentAnswer, AgentSource, TraceStep
from govgraph.agent.tools import DecisionTool, GapTool, RegulatoryTool, StructuredTool
from govgraph.audit.chain import DEFAULT_DB_PATH
from govgraph.llm.interfaces import Embedder, LLMClient


def build_default_agent(
    llm: LLMClient,
    embedder: Embedder,
    driver: Driver,
    *,
    database: str = "neo4j",
    audit_db_path: Path | str = DEFAULT_DB_PATH,
    guardrail: Guardrail | None = None,
    checkpointer: InMemorySaver | None = None,
) -> Agent:
    tools = {
        "regulatory": RegulatoryTool(driver, embedder, database=database).retrieve,
        "structured": StructuredTool(driver, llm, database=database).retrieve,
        "decision": DecisionTool(audit_db_path).retrieve,
        "gap": GapTool(driver, database=database).retrieve,
    }
    guard = guardrail or build_guardrail()
    return Agent(llm=llm, tools=tools, guardrail=guard, checkpointer=checkpointer)


class Agent:
    def __init__(
        self,
        *,
        llm: LLMClient,
        tools: dict[str, Any],
        guardrail: Guardrail,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        self._graph = build_graph(llm, tools, guardrail, checkpointer)

    @staticmethod
    def _to_answer(result: dict[str, Any]) -> AgentAnswer:
        thread_id = str(result.get("thread_id", ""))
        base = {
            "thread_id": thread_id,
            "question": str(result.get("question", "")),
            "route": result.get("route"),
            "sources": [AgentSource.model_validate(item) for item in result.get("sources", [])],
            "trace": [TraceStep.model_validate(item) for item in result.get("trace", [])],
            "guardrail_reasons": list(result.get("guardrail_reasons", [])),
        }
        if "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            first = interrupts[0] if interrupts else None
            pending = getattr(first, "value", first)
            return AgentAnswer(
                **base,
                interrupted=True,
                pending_action=pending if isinstance(pending, dict) else {"value": pending},
            )
        return AgentAnswer(
            **base,
            answer=str(result.get("answer", "")),
            citations=list(result.get("citations", [])),
            grounded=bool(result.get("grounded", True)),
            blocked=bool(result.get("blocked", False)),
        )

    def ask(self, question: str, thread_id: str | None = None) -> AgentAnswer:
        thread = thread_id or uuid.uuid4().hex
        result = self._graph.invoke(
            {"question": question, "thread_id": thread, "trace": []},
            config={"configurable": {"thread_id": thread}},
        )
        return self._to_answer(result)

    def resume(self, thread_id: str, approval: dict[str, Any] | bool | str) -> AgentAnswer:
        result = self._graph.invoke(
            Command(resume=approval),
            config={"configurable": {"thread_id": thread_id}},
        )
        return self._to_answer(result)
