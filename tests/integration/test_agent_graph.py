"""Integration test: Phase 8 agent tools against the real Neo4j graph (non-destructive)."""

from __future__ import annotations

from pathlib import Path

from govgraph.agent.guardrails import LocalGuardrail
from govgraph.agent.models import ToolResult
from govgraph.agent.service import Agent
from govgraph.agent.tools import DecisionTool, GapTool, StructuredTool
from govgraph.audit.chain import AuditLog
from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.llm.fake import FakeLLMClient

DATABASE = get_settings().neo4j_database


class ScriptedLLM(FakeLLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(fixed_response="unused", model_id="scripted")
        self.responses = list(responses)

    def complete(self, messages, *, system=None, **kwargs) -> str:
        self.last_usage = {"input_tokens": 7, "output_tokens": 3}
        return self.responses.pop(0)


def _cleanup(driver) -> None:
    driver.execute_query(
        "MATCH (n) WHERE coalesce(n.id, '') STARTS WITH 'p8test-' "
        "OR n.number IN [9001, 9002] DETACH DELETE n",
        database_=DATABASE,
    )


def _seed(driver) -> None:
    _cleanup(driver)
    driver.execute_query(
        """
        CREATE (a9001:Article {number: 9001})
        CREATE (o9001:Obligation {id: 'p8test-o9001', text: 'Test obligation one'})
        CREATE (a9001)-[:DEFINES]->(o9001)
        CREATE (a9002:Article {number: 9002})
        CREATE (o9002:Obligation {id: 'p8test-o9002', text: 'Test obligation two'})
        CREATE (a9002)-[:DEFINES]->(o9002)
        CREATE (m:ModelVersion {id: 'p8test-model:v1', name: 'test'})
        CREATE (f:Feature {id: 'p8test-f1', name: 'test_feature', classification: 'PERSONAL'})
        CREATE (c:Column {id: 'p8test-c1', name: 'test_feature', classification: 'PERSONAL'})
        CREATE (d:Dataset {id: 'p8test-d1', name: 'Test Dataset'})
        CREATE (t:Team {id: 'p8test-t1', name: 'Test Team'})
        CREATE (m)-[:USES_FEATURE]->(f)-[:DERIVED_FROM]->(c)-[:IN]->(d)-[:OWNED_BY]->(t)
        CREATE (e:Evidence {id: 'p8test-e1', type: 'test'})-[:SATISFIES]->(o9001)
        """,
        database_=DATABASE,
    )


def test_gap_tool_and_agent_end_to_end_on_real_graph() -> None:
    with get_driver() as driver:
        _seed(driver)
        try:
            result = GapTool(driver, database=DATABASE).retrieve("Which obligations lack evidence?")
            assert 9002 in result.meta["articles"]
            gap_9002 = next(s for s in result.sources if s.article == 9002)
            assert "p8test-o9002" in gap_9002.text
            assert all(s.article != 9001 for s in result.sources)

            llm = ScriptedLLM(
                [
                    '{"route": "gap", "reason": "asks for missing evidence"}',
                    "Obligations under Article 9002 lack evidence [Art. 9002].",
                ]
            )
            agent = Agent(
                llm=llm,
                tools={
                    "regulatory": lambda q: ToolResult(),
                    "structured": lambda q: ToolResult(),
                    "decision": lambda q: ToolResult(),
                    "gap": GapTool(driver, database=DATABASE).retrieve,
                },
                guardrail=LocalGuardrail(),
            )
            answer = agent.ask("Which obligations have no evidence attached?")
            assert answer.route == "gap"
            assert answer.grounded is True
            assert "Art. 9002" in answer.citations
            assert any(s.article == 9002 for s in answer.sources)
        finally:
            _cleanup(driver)


def test_structured_text2cypher_lineage_query_and_decision_tool(tmp_path: Path) -> None:
    with get_driver() as driver:
        _seed(driver)
        try:
            query = (
                "MATCH (m:ModelVersion {id: 'p8test-model:v1'})-[:USES_FEATURE]->(f:Feature) "
                "-[:DERIVED_FROM]->(c:Column)-[:IN]->(d:Dataset)-[:OWNED_BY]->(t:Team) "
                "WHERE f.classification IN ['PERSONAL','SPECIAL_CATEGORY'] "
                "RETURN m.id AS model_version, count(DISTINCT f) AS personal_features, "
                "collect(DISTINCT d.name) AS source_datasets, "
                "collect(DISTINCT t.name) AS source_owners"
            )
            tool = StructuredTool(driver, ScriptedLLM([query]), database=DATABASE)
            result = tool.retrieve("Which model versions use personal data and who owns it?")
            assert result.meta["rows"] == 1
            assert "p8test-model:v1" in result.sources[0].text
            assert "Test Team" in result.sources[0].text
        finally:
            _cleanup(driver)

    log = AuditLog(tmp_path / "audit.db")
    decision_id = "22222222-2222-2222-2222-222222222222"
    log.append(
        decision_id,
        "decision",
        {
            "decision_id": decision_id,
            "applicant_id": "A-0100",
            "model_version": "govgraph_credit_scoring:v1",
            "score": 0.8,
            "threshold": 0.5,
            "review_margin": 0.05,
            "model_outcome": "declined",
            "outcome": "declined",
            "routed_to_review": False,
            "reason_codes": [{"text": "High credit amount"}],
            "feature_snapshot": {"x": {"value": 1}},
        },
    )
    decision = DecisionTool(tmp_path / "audit.db").retrieve("Why was A-0100 declined?")
    assert decision.meta["found"] is True
    assert decision.sources[0].label() == f"decision {decision_id}"
    assert decision.meta["chain_ok"] is True
