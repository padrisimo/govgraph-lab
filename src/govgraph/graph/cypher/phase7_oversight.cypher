// Phase 7 queries over Decision and Person nodes (human oversight and audit trail).
// Format: each query starts with "// name: <id>" followed by an optional "// desc: ..." line.

// name: pending_review_queue
// desc: Borderline decisions waiting for a human reviewer.
MATCH (d:Decision)
WHERE d.routedToReview = true
  AND d.outcome = 'pending_review'
  AND NOT (d)-[:REVIEWED_BY]->(:Person)
RETURN d.id AS decision_id,
       d.applicantId AS applicant_id,
       d.modelVersionId AS model_version,
       d.score AS score,
       d.threshold AS threshold,
       d.createdAt AS created_at,
       d.reasonCodes AS reason_codes
ORDER BY d.createdAt;

// name: decision_detail
// desc: Reconstruct one decision with its model version and review history.
MATCH (d:Decision {id: $decision_id})
OPTIONAL MATCH (d)-[:MADE_BY]->(m:ModelVersion)
OPTIONAL MATCH (d)-[r:REVIEWED_BY]->(p:Person)
RETURN d {.*} AS decision,
       m.id AS model_version,
       collect(
           CASE WHEN p IS NULL THEN null ELSE {
               reviewer: p.name,
               action: r.action,
               outcome: r.outcome,
               note: r.note,
               timestamp: r.timestamp
           } END
       ) AS reviews;

// name: reviewed_decisions
// desc: Decisions with a human reviewer, including pending-queue mentees? (overrides visible).
MATCH (d:Decision)-[r:REVIEWED_BY]->(p:Person)
RETURN d.id AS decision_id,
       d.applicantId AS applicant_id,
       d.modelVersionId AS model_version,
       d.modelOutcome AS model_outcome,
       d.outcome AS final_outcome,
       r.action AS action,
       p.name AS reviewer,
       r.note AS note,
       r.timestamp AS reviewed_at
ORDER BY reviewed_at;

// name: overridden_decisions
// desc: Decisions where a human changed the model outcome.
MATCH (d:Decision)-[r:REVIEWED_BY]->(p:Person)
WHERE r.action = 'override'
RETURN d.id AS decision_id,
       d.applicantId AS applicant_id,
       d.modelVersionId AS model_version,
       d.modelOutcome AS model_outcome,
       r.outcome AS override_outcome,
       p.name AS reviewer,
       r.note AS note,
       r.timestamp AS reviewed_at
ORDER BY reviewed_at;

// name: decisions_by_model_version
// desc: Decision counts and outcome breakdown per model version.
MATCH (d:Decision)-[:MADE_BY]->(m:ModelVersion)
RETURN m.id AS model_version,
       count(d) AS decisions,
       sum(CASE WHEN d.routedToReview THEN 1 ELSE 0 END) AS routed_to_review,
       sum(CASE WHEN d.outcome = 'approved' THEN 1 ELSE 0 END) AS approved,
       sum(CASE WHEN d.outcome = 'declined' THEN 1 ELSE 0 END) AS declined,
       sum(CASE WHEN d.outcome = 'pending_review' THEN 1 ELSE 0 END) AS pending_review
ORDER BY model_version;
