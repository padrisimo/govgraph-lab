"""Phase 6: push Evidence nodes into Neo4j and link them to obligations.

Evidence follows the ontology mapping in `ontology/README.md`:
`(Evidence)-[:ABOUT]->(ModelVersion|Dataset)` and `(Evidence)-[:SATISFIES]->(Obligation)`.
"""

from __future__ import annotations

from neo4j import Driver

from govgraph.graph.schema import apply_schema

# Which articles each evidence type supports evidence for. Article numbers come from the
# ingested EU AI Act text; this is an illustrative mapping, not a legal determination.
EVIDENCE_ARTICLES: dict[str, list[int]] = {
    "fairness_report": [10, 15],
    "shap_explanation": [13],
    "model_card": [10, 13, 15],
}

_MERGE_EVIDENCE = """
UNWIND $rows AS row
MERGE (e:Evidence {id: row.id})
SET e.type = row.type,
    e.name = row.name,
    e.path = row.path,
    e.generatedAt = row.generated_at,
    e.gitSha = row.git_sha,
    e.modelVersionId = row.model_version
WITH e, row
MATCH (m:ModelVersion {id: row.model_version})
MERGE (e)-[:ABOUT]->(m)
WITH e, row
UNWIND row.articles AS article_number
MATCH (a:Article {number: article_number})-[:DEFINES]->(o:Obligation)
MERGE (e)-[:SATISFIES]->(o)
"""

_COUNT_EVIDENCE = """
RETURN
  COUNT { MATCH (e:Evidence) } AS evidence,
  COUNT { MATCH (:Evidence)-[:ABOUT]->(:ModelVersion) } AS about_model_versions,
  COUNT { MATCH (:Evidence)-[:SATISFIES]->(:Obligation) } AS satisfies_obligations
"""

OBLIGATIONS_WITHOUT_EVIDENCE = """
MATCH (o:Obligation)
WHERE NOT (o)<-[:SATISFIES]-(:Evidence)
RETURN count(o) AS obligations_without_evidence
"""

OBLIGATIONS_WITH_EVIDENCE = """
MATCH (o:Obligation)
WHERE (o)<-[:SATISFIES]-(:Evidence)
RETURN count(o) AS obligations_with_evidence
"""

EVIDENCE_GAP_BY_ARTICLE = """
MATCH (a:Article)-[:DEFINES]->(o:Obligation)
OPTIONAL MATCH (e:Evidence)-[:SATISFIES]->(o)
WITH a, o, count(DISTINCT e) AS evidence_count
RETURN a.number AS article,
       count(DISTINCT o) AS obligations,
       sum(CASE WHEN evidence_count > 0 THEN 1 ELSE 0 END) AS with_evidence,
       sum(CASE WHEN evidence_count = 0 THEN 1 ELSE 0 END) AS without_evidence
ORDER BY article
"""


def load_evidence(driver: Driver, rows: list[dict], database: str = "neo4j") -> dict[str, int]:
    """MERGE evidence rows and link them to their model version and obligations. Idempotent."""
    apply_schema(driver, database)
    driver.execute_query(_MERGE_EVIDENCE, rows=rows, database_=database)
    records, _, _ = driver.execute_query(_COUNT_EVIDENCE, database_=database)
    return dict(records[0])


def evidence_gap_summary(driver: Driver, database: str = "neo4j") -> dict[str, object]:
    records, _, _ = driver.execute_query(OBLIGATIONS_WITHOUT_EVIDENCE, database_=database)
    without = int(records[0]["obligations_without_evidence"])
    records, _, _ = driver.execute_query(OBLIGATIONS_WITH_EVIDENCE, database_=database)
    with_evidence = int(records[0]["obligations_with_evidence"])
    records, _, _ = driver.execute_query(EVIDENCE_GAP_BY_ARTICLE, database_=database)
    by_article = [
        dict(r)
        for r in records
        if r["article"] in {6, *range(8, 16)}  # obligations were extracted from Arts. 6, 8-15
    ]
    return {
        "obligations_with_evidence": with_evidence,
        "obligations_without_evidence": without,
        "by_article": by_article,
    }
