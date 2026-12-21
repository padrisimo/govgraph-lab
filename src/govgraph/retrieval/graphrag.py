"""Strategy C: GraphRAG = vector seed -> Cypher expansion over the regulatory KG.

Expands the vector seeds through REFERENCES and through shared Concepts:
seed Article -> DEFINES -> Obligation -> ADDRESSES -> Concept -> (inverse) ->
Obligation <- DEFINES <- peer Article.
"""

from __future__ import annotations

from neo4j import Driver

from govgraph.llm.interfaces import Embedder
from govgraph.retrieval.base import Source
from govgraph.retrieval.vector import VectorRetriever

_EXPAND = """
UNWIND $numbers AS number
MATCH (seed:Article {number: number})
OPTIONAL MATCH (seed)-[:REFERENCES]->(ref:Article)
OPTIONAL MATCH (seed)-[:DEFINES]->(:Obligation)-[:ADDRESSES]->(:Concept)
               <-[:ADDRESSES]-(:Obligation)<-[:DEFINES]-(peer:Article)
WHERE peer <> seed
RETURN seed.number AS seed,
       collect(DISTINCT ref.number) AS refs,
       collect(DISTINCT peer.number) AS peers
"""

_FETCH_ARTICLES = """
MATCH (a:Article) WHERE a.number IN $numbers
RETURN a.number AS number, a.text AS text
"""


class GraphRagRetriever:
    def __init__(
        self,
        driver: Driver,
        embedder: Embedder,
        database: str = "neo4j",
        seed_k: int = 3,
    ) -> None:
        self._driver = driver
        self._database = database
        self._seed_k = seed_k
        self._vector = VectorRetriever(driver, embedder, database=database)

    def retrieve(self, question: str, k: int = 5) -> list[Source]:
        seeds = self._vector.retrieve(question, k=self._seed_k)
        if not seeds:
            return []

        records, _, _ = self._driver.execute_query(
            _EXPAND,
            numbers=[seed.article for seed in seeds],
            database_=self._database,
        )
        links: dict[int, int] = {}
        for record in records:
            for neighbour in list(record["refs"]) + list(record["peers"]):
                links[int(neighbour)] = links.get(int(neighbour), 0) + 1

        ordered: list[tuple[int, float]] = [
            (seed.article, seed.score) for seed in seeds if seed.article
        ]
        seen = {article for article, _ in ordered}
        expansions = sorted(
            ((article, count) for article, count in links.items() if article not in seen),
            key=lambda item: (-item[1], item[0]),
        )
        ordered += [(article, 0.5 * count) for article, count in expansions]

        wanted = [article for article, _ in ordered[:k]]
        rows, _, _ = self._driver.execute_query(
            _FETCH_ARTICLES, numbers=wanted, database_=self._database
        )
        texts = {int(row["number"]): row["text"] for row in rows}
        return [
            Source(
                kind="article", id=str(article), article=article, text=texts[article], score=score
            )
            for article, score in ordered[:k]
            if article in texts
        ]
