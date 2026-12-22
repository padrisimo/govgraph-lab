"""Integration test: Decision/Person nodes, REVIEWED_BY edge and Phase 7 Cypher queries."""

from __future__ import annotations

import re
from pathlib import Path

from govgraph.audit.graph import record_decision, sync_graph_from_audit
from govgraph.audit.service import DecisionService
from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver

CYPHER_FILE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "govgraph"
    / "graph"
    / "cypher"
    / "phase7_oversight.cypher"
)
MODEL_VERSION = "govgraph_credit_scoring:v1"


def _query(name: str) -> str:
    queries: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in CYPHER_FILE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"//\s*name:\s*(\S+)", line)
        if match:
            if current:
                queries[current] = "\n".join(buf).strip()
            current, buf = match.group(1), []
        elif not line.strip().startswith("//") and current:
            buf.append(line)
    if current:
        queries[current] = "\n".join(buf).strip()
    return queries[name].rstrip(";")


def _decision_payload(decision_id: str, score: float) -> dict[str, object]:
    return {
        "decision_id": decision_id,
        "applicant_id": f"applicant-{decision_id}",
        "model_version": MODEL_VERSION,
        "score": score,
        "threshold": 0.5,
        "review_margin": 0.05,
        "model_outcome": "declined",
        "outcome": "pending_review",
        "routed_to_review": True,
        "feature_snapshot": {
            "application_features__credit_amount": {
                "value": 5000,
                "timestamp": "2025-01-01T00:00:00+00:00",
            }
        },
        "reason_codes": [
            {
                "feature": "credit_amount",
                "label": "Credit amount (DM)",
                "value": "5000",
                "contribution": 0.4,
                "text": "Credit amount (DM) = 5000 (+0.40 toward decline)",
            }
        ],
    }


def test_decision_review_graph_and_phase7_queries(tmp_path: Path) -> None:
    database = get_settings().neo4j_database
    service = DecisionService(tmp_path / "audit.db", graph_driver_factory=get_driver)
    decision_id = "decision-review-1"
    pending_id = "decision-pending-2"
    service.log.append(decision_id, "decision", _decision_payload(decision_id, 0.512))
    service.log.append(pending_id, "decision", _decision_payload(pending_id, 0.505))

    with get_driver() as driver:
        driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)
        driver.execute_query(
            "CREATE (:ModelVersion {id: $model_version})",
            model_version=MODEL_VERSION,
            database_=database,
        )
        for decision in (decision_id, pending_id):
            record_decision(
                driver,
                decision_id=decision,
                applicant_id=f"applicant-{decision}",
                model_version=MODEL_VERSION,
                score=0.512 if decision == decision_id else 0.505,
                threshold=0.5,
                review_margin=0.05,
                model_outcome="declined",
                outcome="pending_review",
                routed_to_review=True,
                recorded_at="2026-12-22T10:00:00+00:00",
                feature_snapshot={"application_features__credit_amount": {"value": 5000}},
                reason_codes=[],
                audit_seq=1,
                entry_hash="a" * 64,
                database=database,
            )
            # Idempotent: a second write updates in place rather than duplicating.
            record_decision(
                driver,
                decision_id=decision,
                applicant_id=f"applicant-{decision}",
                model_version=MODEL_VERSION,
                score=0.512 if decision == decision_id else 0.505,
                threshold=0.5,
                review_margin=0.05,
                model_outcome="declined",
                outcome="pending_review",
                routed_to_review=True,
                recorded_at="2026-12-22T10:00:00+00:00",
                feature_snapshot={"application_features__credit_amount": {"value": 5000}},
                reason_codes=[],
                audit_seq=1,
                entry_hash="a" * 64,
                database=database,
            )
        records, _, _ = driver.execute_query(
            "MATCH (d:Decision)-[:MADE_BY]->(:ModelVersion {id: $model_version}) "
            "RETURN count(d) AS decisions",
            model_version=MODEL_VERSION,
            database_=database,
        )
        assert records[0]["decisions"] == 2

    review = service.review(
        decision_id, "alice", "override", outcome="approved", note="Documents verified"
    )
    assert review["outcome"] == "approved"

    with get_driver() as driver:
        records, _, _ = driver.execute_query(
            "MATCH (d:Decision {id: $decision_id})-[:REVIEWED_BY]->(p:Person) "
            "RETURN d.outcome AS outcome, p.name AS reviewer",
            decision_id=decision_id,
            database_=database,
        )
        assert dict(records[0]) == {"outcome": "approved", "reviewer": "alice"}

        records, _, _ = driver.execute_query(_query("pending_review_queue"), database_=database)
        assert [row["decision_id"] for row in records] == [pending_id]

        records, _, _ = driver.execute_query(
            _query("decision_detail"), decision_id=decision_id, database_=database
        )
        assert records[0]["model_version"] == MODEL_VERSION
        assert records[0]["reviews"][0]["reviewer"] == "alice"
        assert records[0]["reviews"][0]["action"] == "override"
        assert records[0]["reviews"][0]["note"] == "Documents verified"

        records, _, _ = driver.execute_query(_query("reviewed_decisions"), database_=database)
        assert [(row["decision_id"], row["final_outcome"]) for row in records] == [
            (decision_id, "approved")
        ]
        records, _, _ = driver.execute_query(_query("overridden_decisions"), database_=database)
        assert [row["decision_id"] for row in records] == [decision_id]
        records, _, _ = driver.execute_query(
            _query("decisions_by_model_version"), database_=database
        )
        summary = dict(records[0])
        assert summary == {
            "model_version": MODEL_VERSION,
            "decisions": 2,
            "routed_to_review": 2,
            "approved": 1,
            "declined": 0,
            "pending_review": 1,
        }
        driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)


def test_sync_graph_from_audit_replays_chain_idempotently(tmp_path: Path) -> None:
    database = get_settings().neo4j_database
    decision_id = "decision-sync-1"
    db_path = tmp_path / "audit.db"
    service = DecisionService(db_path, graph_driver_factory=None)
    service.log.append(decision_id, "decision", _decision_payload(decision_id, 0.512))
    service.review(decision_id, "alice", "override", outcome="approved", note="Documents verified")

    try:
        with get_driver() as driver:
            driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)
            driver.execute_query(
                "CREATE (:ModelVersion {id: $model_version})",
                model_version=MODEL_VERSION,
                database_=database,
            )

        counts = sync_graph_from_audit(db_path, database=database)
        assert counts == {"decisions": 1, "reviews": 1}
        assert sync_graph_from_audit(db_path, database=database) == counts

        with get_driver() as driver:
            records, _, _ = driver.execute_query(
                "MATCH (d:Decision {id: $decision_id})-[:MADE_BY]->(m:ModelVersion) "
                "MATCH (d)-[r:REVIEWED_BY]->(p:Person) "
                "RETURN count(d) AS decisions, count(m) AS models, "
                "d.outcome AS outcome, d.auditSeq AS audit_seq, "
                "r.action AS action, r.note AS note, p.name AS reviewer",
                decision_id=decision_id,
                database_=database,
            )
            row = dict(records[0])
            assert row == {
                "decisions": 1,
                "models": 1,
                "outcome": "approved",
                "audit_seq": 1,
                "action": "override",
                "note": "Documents verified",
                "reviewer": "alice",
            }
            records, _, _ = driver.execute_query(_query("pending_review_queue"), database_=database)
            assert list(records) == []
    finally:
        with get_driver() as driver:
            driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)
