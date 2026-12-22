"""Phase 7: Decision and Person nodes in Neo4j (derived view of the audit log)."""

from __future__ import annotations

import json
from pathlib import Path

from neo4j import Driver

from govgraph.audit.chain import DEFAULT_DB_PATH, AuditLog, verify_chain
from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.graph.schema import apply_schema

_RECORD_DECISION = """
MERGE (d:Decision {id: $decision_id})
SET d.applicantId = $applicant_id,
    d.modelVersionId = $model_version,
    d.score = $score,
    d.threshold = $threshold,
    d.reviewMargin = $review_margin,
    d.modelOutcome = $model_outcome,
    d.outcome = $outcome,
    d.routedToReview = $routed_to_review,
    d.createdAt = $recorded_at,
    d.featureSnapshot = $feature_snapshot,
    d.reasonCodes = $reason_codes,
    d.auditSeq = $audit_seq,
    d.auditHash = $entry_hash
WITH d
MATCH (m:ModelVersion {id: $model_version})
MERGE (d)-[:MADE_BY]->(m)
"""

_RECORD_REVIEW = """
MATCH (d:Decision {id: $decision_id})
SET d.outcome = $outcome,
    d.reviewedAt = $reviewed_at,
    d.reviewAction = $action
WITH d
MERGE (p:Person {id: $reviewer_id})
SET p.name = $reviewer
MERGE (d)-[r:REVIEWED_BY]->(p)
SET r.action = $action,
    r.timestamp = $reviewed_at,
    r.outcome = $outcome,
    r.note = $note
"""


def reviewer_id(reviewer: str) -> str:
    return reviewer.strip().lower()


def record_decision(
    driver: Driver,
    *,
    decision_id: str,
    applicant_id: str,
    model_version: str,
    score: float,
    threshold: float,
    review_margin: float,
    model_outcome: str,
    outcome: str,
    routed_to_review: bool,
    recorded_at: str,
    feature_snapshot: dict[str, object],
    reason_codes: list[dict[str, object]],
    audit_seq: int,
    entry_hash: str,
    database: str = "neo4j",
) -> None:
    apply_schema(driver, database)
    driver.execute_query(
        _RECORD_DECISION,
        decision_id=decision_id,
        applicant_id=applicant_id,
        model_version=model_version,
        score=score,
        threshold=threshold,
        review_margin=review_margin,
        model_outcome=model_outcome,
        outcome=outcome,
        routed_to_review=routed_to_review,
        recorded_at=recorded_at,
        feature_snapshot=json.dumps(feature_snapshot, sort_keys=True),
        reason_codes=json.dumps(reason_codes, sort_keys=True),
        audit_seq=audit_seq,
        entry_hash=entry_hash,
        database_=database,
    )


def record_review(
    driver: Driver,
    *,
    decision_id: str,
    reviewer: str,
    action: str,
    outcome: str,
    note: str | None,
    reviewed_at: str,
    database: str = "neo4j",
) -> None:
    apply_schema(driver, database)
    driver.execute_query(
        _RECORD_REVIEW,
        decision_id=decision_id,
        reviewer=reviewer.strip(),
        reviewer_id=reviewer_id(reviewer),
        action=action,
        outcome=outcome,
        note=note,
        reviewed_at=reviewed_at,
        database_=database,
    )


def sync_graph_from_audit(
    db_path: Path | str = DEFAULT_DB_PATH,
    database: str | None = None,
) -> dict[str, int]:
    """Replay the verified audit chain into Neo4j (idempotent projection)."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Audit log not found: {path}")
    chain = verify_chain(path)
    if not chain["ok"]:
        raise RuntimeError(
            f"Audit chain failed verification; refusing to project: {chain['errors']}"
        )
    db = database or get_settings().neo4j_database
    counts = {"decisions": 0, "reviews": 0}
    with get_driver() as driver:
        apply_schema(driver, db)
        for entry in AuditLog(path).entries():
            payload = entry["payload"]
            if not isinstance(payload, dict):
                raise ValueError(f"Invalid audit payload at seq {entry['seq']}")
            if entry["kind"] == "decision":
                record_decision(
                    driver,
                    decision_id=str(payload["decision_id"]),
                    applicant_id=str(payload["applicant_id"]),
                    model_version=str(payload["model_version"]),
                    score=float(payload["score"]),
                    threshold=float(payload["threshold"]),
                    review_margin=float(payload["review_margin"]),
                    model_outcome=str(payload["model_outcome"]),
                    outcome=str(payload["outcome"]),
                    routed_to_review=bool(payload["routed_to_review"]),
                    recorded_at=str(entry["recorded_at"]),
                    feature_snapshot=dict(payload["feature_snapshot"]),
                    reason_codes=list(payload["reason_codes"]),
                    audit_seq=int(entry["seq"]),
                    entry_hash=str(entry["entry_hash"]),
                    database=db,
                )
                counts["decisions"] += 1
            elif entry["kind"] == "review":
                note = payload.get("note")
                record_review(
                    driver,
                    decision_id=str(payload["decision_id"]),
                    reviewer=str(payload["reviewer"]),
                    action=str(payload["action"]),
                    outcome=str(payload["outcome"]),
                    note=str(note) if note is not None else None,
                    reviewed_at=str(entry["recorded_at"]),
                    database=db,
                )
                counts["reviews"] += 1
    return counts


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DB_PATH
    print(json.dumps(sync_graph_from_audit(target), indent=2))
