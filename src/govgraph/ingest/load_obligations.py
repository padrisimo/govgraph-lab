"""Load extracted obligations, roles and concepts into Neo4j. Idempotent (MERGE only)."""

from __future__ import annotations

from neo4j import Driver

from govgraph.graph.schema import apply_schema
from govgraph.ingest.extraction_schemas import ExtractedObligationRecord

_MERGE_FROM_ARTICLE = """
UNWIND $rows AS row
MATCH (a:Article {number: row.article_number})
MERGE (o:Obligation {id: row.id})
SET o.text = row.text,
    o.modality = row.modality,
    o.condition = row.condition,
    o.article = row.article_number,
    o.sourceDocument = row.source_document,
    o.chunkId = row.chunk_id,
    o.runId = row.run_id,
    o.modelId = row.model_id
MERGE (a)-[rel:DEFINES]->(o)
SET rel.sourceDocument = row.source_document,
    rel.chunkId = row.chunk_id,
    rel.runId = row.run_id,
    rel.modelId = row.model_id
"""

_MERGE_FROM_ANNEX_POINT = """
UNWIND $rows AS row
MATCH (p:AnnexPoint {id: row.annex_point_id})
MERGE (o:Obligation {id: row.id})
SET o.text = row.text,
    o.modality = row.modality,
    o.condition = row.condition,
    o.sourceDocument = row.source_document,
    o.chunkId = row.chunk_id,
    o.runId = row.run_id,
    o.modelId = row.model_id
MERGE (p)-[rel:DEFINES]->(o)
SET rel.sourceDocument = row.source_document,
    rel.chunkId = row.chunk_id,
    rel.runId = row.run_id,
    rel.modelId = row.model_id
"""

_MERGE_ROLES = """
UNWIND $rows AS row
MATCH (o:Obligation {id: row.id})
MERGE (r:Role {normalizedName: row.normalized_role})
ON CREATE SET r.name = row.subject_role
MERGE (o)-[rel:HAS_SUBJECT_ROLE]->(r)
SET rel.sourceDocument = row.source_document,
    rel.chunkId = row.chunk_id,
    rel.runId = row.run_id,
    rel.modelId = row.model_id
"""

_MERGE_CONCEPTS = """
UNWIND $rows AS row
MATCH (o:Obligation {id: row.id})
MERGE (c:Concept {normalizedName: row.normalized_concept})
ON CREATE SET c.name = row.concept_name
MERGE (o)-[rel:ADDRESSES]->(c)
SET rel.sourceDocument = row.source_document,
    rel.chunkId = row.chunk_id,
    rel.runId = row.run_id,
    rel.modelId = row.model_id
"""

_COUNT_OBLIGATIONS = """
RETURN
  COUNT { MATCH (o:Obligation) } AS obligations,
  COUNT { MATCH (r:Role) } AS roles,
  COUNT { MATCH (c:Concept) } AS concepts,
  COUNT { MATCH (:Article)-[:DEFINES]->(:Obligation) } AS defines_from_articles,
  COUNT { MATCH (:AnnexPoint)-[:DEFINES]->(:Obligation) } AS defines_from_annex_points,
  COUNT { MATCH (:Obligation)-[:HAS_SUBJECT_ROLE]->(:Role) } AS has_subject_role,
  COUNT { MATCH (:Obligation)-[:ADDRESSES]->(:Concept) } AS addresses
"""


def _base_row(record: ExtractedObligationRecord) -> dict:
    return {
        "id": record.id,
        "text": record.text,
        "modality": record.modality,
        "condition": record.condition,
        "source_document": record.source_document,
        "chunk_id": record.chunk_id,
        "run_id": record.run_id,
        "model_id": record.model_id,
    }


def load_obligations(
    driver: Driver, records: list[ExtractedObligationRecord], database: str = "neo4j"
) -> None:
    apply_schema(driver, database)

    article_rows = [
        {**_base_row(r), "article_number": int(r.source_key)}
        for r in records
        if r.source_type == "Article"
    ]
    annex_rows = [
        {**_base_row(r), "annex_point_id": r.source_key}
        for r in records
        if r.source_type == "AnnexPoint"
    ]
    driver.execute_query(_MERGE_FROM_ARTICLE, rows=article_rows, database_=database)
    driver.execute_query(_MERGE_FROM_ANNEX_POINT, rows=annex_rows, database_=database)

    driver.execute_query(
        _MERGE_ROLES,
        rows=[
            {
                "id": r.id,
                "normalized_role": r.normalized_role,
                "subject_role": r.subject_role,
                "source_document": r.source_document,
                "chunk_id": r.chunk_id,
                "run_id": r.run_id,
                "model_id": r.model_id,
            }
            for r in records
        ],
        database_=database,
    )

    concept_rows = [
        {
            "id": r.id,
            "normalized_concept": normalized,
            "concept_name": raw,
            "source_document": r.source_document,
            "chunk_id": r.chunk_id,
            "run_id": r.run_id,
            "model_id": r.model_id,
        }
        for r in records
        for raw, normalized in zip(r.concepts, r.normalized_concepts, strict=True)
    ]
    driver.execute_query(_MERGE_CONCEPTS, rows=concept_rows, database_=database)


def count_obligations(driver: Driver, database: str = "neo4j") -> dict[str, int]:
    records, _, _ = driver.execute_query(_COUNT_OBLIGATIONS, database_=database)
    return dict(records[0])
