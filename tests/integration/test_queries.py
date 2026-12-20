import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from neo4j import Driver

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.ingest.load_ai_act import RAW_HTML, load_ai_act
from govgraph.ingest.parse_ai_act import parse_ai_act

CYPHER_FILE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "govgraph"
    / "graph"
    / "cypher"
    / "phase1_explore.cypher"
)
PARAMS = {"article_lookup": {"number": 14}}


def load_queries() -> dict[str, str]:
    queries: dict[str, str] = {}
    name: str | None = None
    buf: list[str] = []
    for line in CYPHER_FILE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"//\s*name:\s*(\S+)", line)
        if m:
            if name:
                queries[name] = "\n".join(buf).strip()
            name, buf = m.group(1), []
        elif not line.strip().startswith("//") and name:
            buf.append(line)
    if name:
        queries[name] = "\n".join(buf).strip()
    return queries


@pytest.fixture(scope="module")
def driver() -> Iterator[Driver]:
    database = get_settings().neo4j_database
    with get_driver() as d:
        d.execute_query("MATCH (n) DETACH DELETE n", database_=database)
        load_ai_act(d, parse_ai_act(RAW_HTML), database=database)
        d.execute_query("CALL db.awaitIndexes(30)", database_=database)
        yield d


def test_at_least_15_queries_documented() -> None:
    assert len(load_queries()) >= 15


@pytest.mark.parametrize("name", sorted(load_queries()))
def test_query_runs_and_returns_rows(driver: Driver, name: str) -> None:
    database = get_settings().neo4j_database
    records, _, _ = driver.execute_query(
        load_queries()[name], database_=database, **PARAMS.get(name, {})
    )
    assert len(records) > 0


def test_specific_answers(driver: Driver) -> None:
    database = get_settings().neo4j_database
    queries = load_queries()

    rec = driver.execute_query(queries["article_lookup"], database_=database, number=14).records[0]
    assert rec["title"] == "Human oversight"

    recs = driver.execute_query(queries["annex_iii_points"], database_=database).records
    assert len(recs) == 8

    rec = driver.execute_query(queries["shortest_path_2_to_113"], database_=database).records[0]
    assert rec["path"] == [2, 6, 113]
    assert rec["hops"] == 2

    recs = driver.execute_query(queries["chapters_with_article_counts"], database_=database).records
    assert sum(r["articles"] for r in recs) == 113

    recs = driver.execute_query(queries["fulltext_human_oversight"], database_=database).records
    assert 14 in [r["article"] for r in recs]
