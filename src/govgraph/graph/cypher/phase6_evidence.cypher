// Phase 6 queries over Evidence nodes linking model governance artifacts to obligations.
// Format: each query starts with "// name: <id>" followed by an optional "// desc: ..." line.

// name: obligations_without_evidence
// desc: Gap query: obligations with no Evidence-SATISFIES edge.
MATCH (o:Obligation)
WHERE NOT (o)<-[:SATISFIES]-(:Evidence)
RETURN count(o) AS obligations_without_evidence;

// name: gap_obligations_by_article
// desc: Gap analysis per article: obligations with and without evidence.
MATCH (a:Article)-[:DEFINES]->(o:Obligation)
OPTIONAL MATCH (e:Evidence)-[:SATISFIES]->(o)
WITH a, o, count(DISTINCT e) AS evidence_count
RETURN a.number AS article,
       count(DISTINCT o) AS obligations,
       sum(CASE WHEN evidence_count > 0 THEN 1 ELSE 0 END) AS with_evidence,
       sum(CASE WHEN evidence_count = 0 THEN 1 ELSE 0 END) AS without_evidence
ORDER BY article;

// name: evidence_for_article
// desc: Which evidence artifacts support obligations of a given article.
MATCH (e:Evidence)-[:SATISFIES]->(o:Obligation)<-[:DEFINES]-(a:Article {number: $article})
RETURN a.number AS article, e.type AS evidence_type, e.id AS evidence_id,
       collect(DISTINCT o.id) AS obligation_ids
ORDER BY evidence_type;

// name: evidence_by_model_version
// desc: Evidence nodes attached to each model version and the files they point to.
MATCH (e:Evidence)-[:ABOUT]->(m:ModelVersion)
RETURN m.id AS model_version, e.type AS evidence_type, e.id AS evidence_id, e.path AS path
ORDER BY model_version, evidence_type;

// name: obligations_with_evidence_detail
// desc: Obligations covered by evidence, with the supporting evidence types.
MATCH (e:Evidence)-[:SATISFIES]->(o:Obligation)<-[:DEFINES]-(a:Article)
RETURN a.number AS article, o.id AS obligation_id, o.text AS text,
       collect(DISTINCT e.type) AS evidence_types
ORDER BY article, obligation_id;
