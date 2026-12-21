"""Neo4j schema for the regulatory graph (Phase 1). Idempotent DDL."""

from __future__ import annotations

from neo4j import Driver

CONSTRAINTS = [
    "CREATE CONSTRAINT regulation_id IF NOT EXISTS FOR (r:Regulation) REQUIRE r.id IS UNIQUE",
    "CREATE CONSTRAINT chapter_number IF NOT EXISTS FOR (c:Chapter) REQUIRE c.number IS UNIQUE",
    "CREATE CONSTRAINT article_number IF NOT EXISTS FOR (a:Article) REQUIRE a.number IS UNIQUE",
    "CREATE CONSTRAINT annex_number IF NOT EXISTS FOR (x:Annex) REQUIRE x.number IS UNIQUE",
    "CREATE CONSTRAINT annex_point_id IF NOT EXISTS FOR (p:AnnexPoint) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT obligation_id IF NOT EXISTS FOR (o:Obligation) REQUIRE o.id IS UNIQUE",
    "CREATE CONSTRAINT role_name IF NOT EXISTS FOR (r:Role) REQUIRE r.normalizedName IS UNIQUE",
    (
        "CREATE CONSTRAINT concept_name IF NOT EXISTS "
        "FOR (c:Concept) REQUIRE c.normalizedName IS UNIQUE"
    ),
]

INDEXES = [
    "CREATE FULLTEXT INDEX article_fulltext IF NOT EXISTS "
    "FOR (a:Article) ON EACH [a.title, a.text]",
    "CREATE FULLTEXT INDEX obligation_fulltext IF NOT EXISTS FOR (o:Obligation) ON EACH [o.text]",
]


def apply_schema(driver: Driver, database: str = "neo4j") -> None:
    with driver.session(database=database) as session:
        for stmt in CONSTRAINTS + INDEXES:
            session.run(stmt).consume()
