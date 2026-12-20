from collections.abc import Iterator

import pytest
from neo4j import Driver

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.ingest.load_ai_act import RAW_HTML, count_graph, load_ai_act, reference_rows
from govgraph.ingest.parse_ai_act import parse_ai_act


def _wipe(driver: Driver, database: str) -> None:
    driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)


@pytest.fixture(scope="module")
def loaded() -> Iterator[tuple[Driver, str]]:
    doc = parse_ai_act(RAW_HTML)
    database = get_settings().neo4j_database
    with get_driver() as driver:
        _wipe(driver, database)
        load_ai_act(driver, doc, database=database)
        yield driver, database
        _wipe(driver, database)


def test_loads_expected_structure(loaded: tuple[Driver, str]) -> None:
    driver, database = loaded
    counts = count_graph(driver, database)
    assert counts["regulations"] == 1
    assert counts["chapters"] == 13
    assert counts["articles"] == 113
    assert counts["annexes"] == 13
    assert counts["annex_points"] == 8
    assert counts["references"] == len(reference_rows(parse_ai_act(RAW_HTML))), (
        "REFERENCES edges should match deterministic extraction"
    )


def test_reload_is_idempotent(loaded: tuple[Driver, str]) -> None:
    driver, database = loaded
    before = count_graph(driver, database)
    load_ai_act(driver, parse_ai_act(RAW_HTML), database=database)
    after = count_graph(driver, database)
    assert after == before


def test_article_6_is_linked_to_its_chapter(loaded: tuple[Driver, str]) -> None:
    driver, database = loaded
    records, _, _ = driver.execute_query(
        """
        MATCH (c:Chapter)-[:HAS_ARTICLE]->(a:Article {number: 6})
        RETURN c.number AS chapter, a.title AS title
        """,
        database_=database,
    )
    assert len(records) == 1
    assert records[0]["chapter"] == "III"
    assert records[0]["title"] == "Classification rules for high-risk AI systems"
