"""Load the parsed EU AI Act into Neo4j. Idempotent: MERGE only, safe to re-run.

Run: uv run python -m govgraph.ingest.load_ai_act  (or `make ingest`)
"""

from __future__ import annotations

from pathlib import Path

from neo4j import Driver

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.graph.schema import apply_schema
from govgraph.ingest.models import AIActDocument
from govgraph.ingest.parse_ai_act import parse_ai_act
from govgraph.ingest.references import extract_references

ROOT = Path(__file__).resolve().parents[3]
RAW_HTML = ROOT / "data" / "raw" / "eu_ai_act_2024_1689_en.html"
REGULATION_ID = "EU-AI-ACT-2024-1689"

_MERGE_REGULATION_AND_CHAPTERS = """
MERGE (r:Regulation {id: $regulation_id})
SET r.title = $title
WITH r
UNWIND $chapters AS row
MERGE (c:Chapter {number: row.number})
SET c.title = row.title
MERGE (r)-[:HAS_CHAPTER]->(c)
"""

_MERGE_ARTICLES = """
UNWIND $articles AS row
MATCH (c:Chapter {number: row.chapter})
MERGE (a:Article {number: row.number})
SET a.title = row.title, a.text = row.text, a.section = row.section
MERGE (c)-[:HAS_ARTICLE]->(a)
"""

_MERGE_ANNEXES = """
MATCH (r:Regulation {id: $regulation_id})
UNWIND $annexes AS row
MERGE (x:Annex {number: row.number})
SET x.title = row.title
MERGE (r)-[:HAS_ANNEX]->(x)
"""

_MERGE_ANNEX_POINTS = """
UNWIND $points AS row
MATCH (x:Annex {number: row.annex})
MERGE (p:AnnexPoint {id: row.id})
SET p.number = row.number, p.title = row.title
MERGE (x)-[:HAS_POINT]->(p)
"""

_MERGE_REFERENCES = """
UNWIND $refs AS row
MATCH (src:Article {number: row.source})
MATCH (dst:Article {number: row.target})
MERGE (src)-[rel:REFERENCES]->(dst)
SET rel.method = 'deterministic-regex'
"""

_COUNT_GRAPH = """
RETURN
  COUNT { MATCH (n:Regulation) } AS regulations,
  COUNT { MATCH (n:Chapter) } AS chapters,
  COUNT { MATCH (n:Article) } AS articles,
  COUNT { MATCH (n:Annex) } AS annexes,
  COUNT { MATCH (n:AnnexPoint) } AS annex_points,
  COUNT { MATCH ()-[r:REFERENCES]->() } AS references
"""


def reference_rows(doc: AIActDocument) -> list[dict[str, int]]:
    max_article = len(doc.articles)
    rows = []
    for article in doc.articles:
        for target in sorted(extract_references(article.text)):
            if target != article.number and 1 <= target <= max_article:
                rows.append({"source": article.number, "target": target})
    return rows


def load_ai_act(driver: Driver, doc: AIActDocument, database: str = "neo4j") -> None:
    apply_schema(driver, database)
    driver.execute_query(
        _MERGE_REGULATION_AND_CHAPTERS,
        regulation_id=REGULATION_ID,
        title=doc.title,
        chapters=[c.model_dump() for c in doc.chapters],
        database_=database,
    )
    driver.execute_query(
        _MERGE_ARTICLES,
        articles=[a.model_dump() for a in doc.articles],
        database_=database,
    )
    driver.execute_query(
        _MERGE_ANNEXES,
        regulation_id=REGULATION_ID,
        annexes=[a.model_dump() for a in doc.annexes],
        database_=database,
    )
    driver.execute_query(
        _MERGE_ANNEX_POINTS,
        points=[
            {"id": f"{p.annex}-{p.number}", "annex": p.annex, "number": p.number, "title": p.title}
            for p in doc.annex_points
        ],
        database_=database,
    )
    driver.execute_query(
        _MERGE_REFERENCES,
        refs=reference_rows(doc),
        database_=database,
    )


def count_graph(driver: Driver, database: str = "neo4j") -> dict[str, int]:
    records, _, _ = driver.execute_query(_COUNT_GRAPH, database_=database)
    return dict(records[0])


def main() -> None:
    doc = parse_ai_act(RAW_HTML)
    settings = get_settings()
    with get_driver() as driver:
        load_ai_act(driver, doc, database=settings.neo4j_database)
        counts = count_graph(driver, database=settings.neo4j_database)
    for key, value in counts.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
