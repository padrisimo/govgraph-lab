"""Strategy B: hybrid retrieval = vector + BM25 fulltext, fused with RRF."""

from __future__ import annotations

import re

from neo4j import Driver

from govgraph.llm.interfaces import Embedder
from govgraph.retrieval.base import Source
from govgraph.retrieval.metrics import rrf_fuse
from govgraph.retrieval.vector import VectorRetriever

_FULLTEXT_QUERY = """
CALL db.index.fulltext.queryNodes($index, $query) YIELD node, score
RETURN node.number AS number, node.text AS text, score
LIMIT $k
"""

# Lucene syntax would choke on punctuation; keep plain word tokens and drop noise words.
_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "what",
    "which",
    "does",
    "with",
    "under",
    "must",
    "should",
    "shall",
    "are",
    "was",
    "were",
    "its",
    "their",
    "from",
    "into",
    "have",
    "has",
    "how",
    "when",
    "where",
    "who",
    "why",
    "our",
    "regarding",
    "require",
}


def to_fulltext_query(question: str) -> str:
    tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9]+", question.lower()) if len(t) > 2]
    return " ".join(t for t in tokens if t not in _STOPWORDS)


class HybridRetriever:
    def __init__(
        self,
        driver: Driver,
        embedder: Embedder,
        database: str = "neo4j",
        fulltext_index: str = "article_fulltext",
    ) -> None:
        self._driver = driver
        self._database = database
        self._fulltext_index = fulltext_index
        self._vector = VectorRetriever(driver, embedder, database=database)

    def _fulltext(self, question: str, k: int) -> list[Source]:
        query = to_fulltext_query(question)
        if not query:
            return []
        records, _, _ = self._driver.execute_query(
            _FULLTEXT_QUERY, index=self._fulltext_index, query=query, k=k, database_=self._database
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

    def retrieve(self, question: str, k: int = 5) -> list[Source]:
        vector_hits = self._vector.retrieve(question, k=k)
        fulltext_hits = self._fulltext(question, k=k)
        by_id = {source.id: source for source in vector_hits + fulltext_hits}
        fused = rrf_fuse([[s.id for s in vector_hits], [s.id for s in fulltext_hits]])
        return [by_id[doc_id] for doc_id in fused[:k]]
