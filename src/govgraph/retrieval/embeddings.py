"""Embed Article/Obligation texts with Titan V2 and create Neo4j vector indexes.

Run: uv run python -m govgraph.retrieval.embeddings   (or `make embed`)
Embeddings are cached on disk, so re-running is free.
"""

from __future__ import annotations

from pathlib import Path

from neo4j import Driver

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.graph.schema import apply_schema
from govgraph.llm import BedrockEmbedder, CachedEmbedder, Embedder

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache" / "embed"

_ARTICLES = "MATCH (a:Article) RETURN a.number AS number, a.text AS text ORDER BY a.number"
_OBLIGATIONS = "MATCH (o:Obligation) RETURN o.id AS id, o.text AS text ORDER BY o.id"

_SET_ARTICLE_EMBEDDING = (
    "UNWIND $rows AS row MATCH (a:Article {number: row.number}) SET a.embedding = row.embedding"
)
_SET_OBLIGATION_EMBEDDING = (
    "UNWIND $rows AS row MATCH (o:Obligation {id: row.id}) SET o.embedding = row.embedding"
)

_VECTOR_INDEX = (
    "CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON n.embedding "
    "OPTIONS {{indexConfig: {{`vector.dimensions`: {dimensions}, "
    "`vector.similarity_function`: 'cosine'}}}}"
)

_COUNT_EMBEDDED = """
RETURN
  COUNT { MATCH (a:Article) WHERE a.embedding IS NOT NULL } AS articles,
  COUNT { MATCH (o:Obligation) WHERE o.embedding IS NOT NULL } AS obligations
"""


def _embed_rows(
    driver: Driver,
    embedder: Embedder,
    query: str,
    key: str,
    set_query: str,
    database: str,
) -> int:
    records, _, _ = driver.execute_query(query, database_=database)
    rows = [dict(r) for r in records]
    if not rows:
        return 0
    vectors = embedder.embed([row["text"] for row in rows])
    driver.execute_query(
        set_query,
        rows=[
            {key: row[key], "embedding": vector} for row, vector in zip(rows, vectors, strict=True)
        ],
        database_=database,
    )
    return len(rows)


def create_vector_indexes(driver: Driver, dimensions: int, database: str = "neo4j") -> None:
    with driver.session(database=database) as session:
        for name, label in (
            ("article_embeddings", "Article"),
            ("obligation_embeddings", "Obligation"),
        ):
            session.run(
                _VECTOR_INDEX.format(name=name, label=label, dimensions=dimensions)
            ).consume()


def embed_graph(driver: Driver, embedder: Embedder, database: str = "neo4j") -> dict[str, int]:
    """Embed every Article and Obligation, then (re)create the vector indexes."""
    apply_schema(driver, database)
    create_vector_indexes(driver, embedder.dimension, database)
    articles = _embed_rows(driver, embedder, _ARTICLES, "number", _SET_ARTICLE_EMBEDDING, database)
    obligations = _embed_rows(
        driver, embedder, _OBLIGATIONS, "id", _SET_OBLIGATION_EMBEDDING, database
    )
    return {"articles": articles, "obligations": obligations}


def count_embedded(driver: Driver, database: str = "neo4j") -> dict[str, int]:
    records, _, _ = driver.execute_query(_COUNT_EMBEDDED, database_=database)
    return dict(records[0])


def main() -> None:
    settings = get_settings()
    embedder = CachedEmbedder(BedrockEmbedder(), CACHE_DIR)
    with get_driver() as driver:
        counts = embed_graph(driver, embedder, database=settings.neo4j_database)
        embedded = count_embedded(driver, database=settings.neo4j_database)
    print(f"embedded: {counts} (model {embedder.model_id}, dim {embedder.dimension})")
    print(f"nodes with embedding: {embedded}")


if __name__ == "__main__":
    main()
