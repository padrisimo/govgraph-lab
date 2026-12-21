"""Retriever plumbing against the real graph. Skips until `make embed` has run."""

import pytest

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.retrieval.embeddings import count_embedded
from govgraph.retrieval.graphrag import _EXPAND
from govgraph.retrieval.vector import _VECTOR_QUERY


@pytest.fixture(scope="module")
def driver():
    with get_driver() as d:
        yield d


def test_embeddings_and_indexes_exist(driver):
    settings = get_settings()
    counts = count_embedded(driver, database=settings.neo4j_database)
    if counts["articles"] == 0:
        pytest.skip("graph not embedded; run `make embed`")
    assert counts["obligations"] > 0
    indexes, _, _ = driver.execute_query(
        "SHOW INDEXES YIELD name RETURN name", database_=settings.neo4j_database
    )
    names = {record["name"] for record in indexes}
    assert {"article_embeddings", "obligation_embeddings", "article_fulltext"} <= names


def test_vector_query_returns_the_node_whose_embedding_we_pass(driver):
    settings = get_settings()
    records, _, _ = driver.execute_query(
        "MATCH (a:Article {number: 14}) RETURN a.embedding AS embedding",
        database_=settings.neo4j_database,
    )
    embedding = records[0]["embedding"]
    if embedding is None:
        pytest.skip("graph not embedded; run `make embed`")
    hits, _, _ = driver.execute_query(
        _VECTOR_QUERY,
        index="article_embeddings",
        k=3,
        embedding=embedding,
        database_=settings.neo4j_database,
    )
    assert int(hits[0]["number"]) == 14


def test_graph_expansion_returns_neighbours_for_article_9(driver):
    settings = get_settings()
    counts, _, _ = driver.execute_query(
        "MATCH (o:Obligation) RETURN count(o) AS n", database_=settings.neo4j_database
    )
    if counts[0]["n"] == 0:
        pytest.skip("no obligations loaded; run `make ingest && make extract`")
    records, _, _ = driver.execute_query(_EXPAND, numbers=[9], database_=settings.neo4j_database)
    row = records[0]
    assert row["seed"] == 9
    assert 13 in row["refs"] or 72 in row["refs"]  # Art. 9 cites Art. 13 and Art. 72
    assert row["peers"]
