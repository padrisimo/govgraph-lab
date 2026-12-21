"""Strategy A: vector-only retrieval over Article embeddings (HNSW via Neo4j)."""

from __future__ import annotations

from neo4j import Driver

from govgraph.llm.interfaces import Embedder
from govgraph.retrieval.base import Source

_VECTOR_QUERY = """
CALL db.index.vector.queryNodes($index, $k, $embedding) YIELD node, score
RETURN node.number AS number, node.text AS text, score
ORDER BY score DESC
"""


class VectorRetriever:
    def __init__(
        self,
        driver: Driver,
        embedder: Embedder,
        database: str = "neo4j",
        index: str = "article_embeddings",
    ) -> None:
        self._driver = driver
        self._embedder = embedder
        self._database = database
        self._index = index

    def retrieve(self, question: str, k: int = 5) -> list[Source]:
        embedding = self._embedder.embed([question])[0]
        records, _, _ = self._driver.execute_query(
            _VECTOR_QUERY,
            index=self._index,
            k=k,
            embedding=embedding,
            database_=self._database,
        )
        return [
            Source(
                kind="article",
                id=str(record["number"]),
                article=int(record["number"]),
                text=record["text"],
                score=float(record["score"]),
            )
            for record in records
        ]
