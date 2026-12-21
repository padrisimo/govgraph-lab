from pathlib import Path

import pytest
import yaml

from govgraph.llm import FakeLLMClient
from govgraph.retrieval.base import Source, format_context
from govgraph.retrieval.hybrid import to_fulltext_query
from govgraph.retrieval.qa import parse_verdict
from govgraph.retrieval.text2cypher import (
    UnsafeCypherError,
    rows_to_sources,
    validate_cypher,
)

GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "golden.yaml"
VALID_TYPES = {"single_hop", "multi_hop", "aggregation", "global"}


@pytest.mark.parametrize(
    "bad",
    [
        "MATCH (n) DETACH DELETE n",
        "CREATE (n:Article {number: 999})",
        "MATCH (n) SET n.text = 'x' RETURN n",
        "MERGE (n:Role {normalizedName: 'x'})",
        "MATCH (n) RETURN n; MATCH (m) DELETE m",
        "CALL apoc.periodic.iterate('MATCH (n) RETURN n', 'DELETE n', {})",
        "CALL dbms.security.createUser('x', 'y')",
        "LOAD CSV FROM 'file:///x' AS row RETURN row",
        "",
    ],
)
def test_validate_cypher_rejects_writes_and_empty(bad):
    with pytest.raises(UnsafeCypherError):
        validate_cypher(bad)


def test_validate_cypher_accepts_read_query_and_strips_fences():
    query = (
        "```cypher\nMATCH (a:Article {number: 14}) RETURN a.number AS article, a.text AS text\n```"
    )
    assert validate_cypher(query).startswith("MATCH (a:Article")


def test_validate_cypher_allows_keyword_words_inside_literals():
    query = (
        "MATCH (a:Article) WHERE toLower(a.text) CONTAINS 'use' "
        "RETURN a.number AS article, a.title AS text"
    )
    assert validate_cypher(query) == query


def test_rows_to_sources_maps_articles_and_dedupes():
    rows = [
        {"article": 9, "text": "risk"},
        {"article": 9.0, "text": "risk again"},
        {"article": 10, "text": "data"},
        {"count": 4, "article": 15},
    ]
    sources = rows_to_sources(rows, limit=5)
    assert [(s.article, s.text) for s in sources] == [
        (9, "risk"),
        (10, "data"),
        (15, "count=4"),
    ]


def test_to_fulltext_query_drops_punctuation_and_stopwords():
    assert to_fulltext_query("What does Article 14 require regarding human oversight?") == (
        "article human oversight"
    )


def test_parse_verdict_handles_markdown_and_garbage():
    assert parse_verdict('```json\n{"faithful": true, "relevant": false, "reason": "ok"}\n```') == {
        "faithful": True,
        "relevant": False,
        "reason": "ok",
    }
    assert parse_verdict("no json here")["faithful"] is False


def test_format_context_labels_and_caps():
    sources = [
        Source(kind="article", id="14", article=14, text="human oversight"),
        Source(kind="article", id="9", article=9, text="x" * 100),
    ]
    context = format_context(sources, max_chars=50)
    assert "[Art. 14] human oversight" in context
    assert len(context) < 120


def test_golden_set_shape_and_size():
    items = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    assert len(items) >= 30
    assert len({item["id"] for item in items}) == len(items)
    assert {item["type"] for item in items} == VALID_TYPES
    for item in items:
        assert item["question"].strip()
        assert item["reference_answer"].strip()
        assert item["expected_articles"]
        assert all(1 <= n <= 113 for n in item["expected_articles"])


def test_fake_llm_still_works_with_interface():
    assert FakeLLMClient("ok").complete([{"role": "user", "content": "hi"}]) == "ok"
