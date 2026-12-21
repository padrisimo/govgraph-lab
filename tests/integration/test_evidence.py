"""Integration test: Evidence nodes link model artifacts to obligations and gap query updates."""

from __future__ import annotations

import re
from pathlib import Path

from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.ml.evidence import (
    EVIDENCE_ARTICLES,
    evidence_gap_summary,
    load_evidence,
)

CYPHER_FILE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "govgraph"
    / "graph"
    / "cypher"
    / "phase6_evidence.cypher"
)


def _query(name: str) -> str:
    queries: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in CYPHER_FILE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"//\s*name:\s*(\S+)", line)
        if match:
            if current:
                queries[current] = "\n".join(buf).strip()
            current, buf = match.group(1), []
        elif not line.strip().startswith("//") and current:
            buf.append(line)
    if current:
        queries[current] = "\n".join(buf).strip()
    return queries[name].rstrip(";")


def _evidence_row(model_version: str, kind: str, article_numbers: list[int]) -> dict:
    return {
        "id": f"evidence:{kind}:{model_version}",
        "type": kind,
        "name": f"{kind} {model_version}",
        "path": f"evals/results/{kind}.md",
        "generated_at": "2026-12-21T00:00:00+00:00",
        "git_sha": "test",
        "model_version": model_version,
        "articles": article_numbers,
    }


def test_evidence_loads_idempotently_and_closes_obligation_gaps() -> None:
    database = get_settings().neo4j_database
    with get_driver() as driver:
        driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)
        driver.execute_query(
            """
            CREATE (a10:Article {number: 10})-[:DEFINES]->(:Obligation {id: 't10'})
            CREATE (a13:Article {number: 13})-[:DEFINES]->(:Obligation {id: 't13'})
            CREATE (a15:Article {number: 15})-[:DEFINES]->(:Obligation {id: 't15'})
            CREATE (a99:Article {number: 99})-[:DEFINES]->(:Obligation {id: 't99'})
            CREATE (:ModelVersion {id: 'govgraph_credit_scoring:v1'})
            """,
            database_=database,
        )
        before = evidence_gap_summary(driver, database=database)
        assert before["obligations_with_evidence"] == 0
        assert before["obligations_without_evidence"] == 4

        rows = [
            _evidence_row(
                "govgraph_credit_scoring:v1",
                "fairness_report",
                EVIDENCE_ARTICLES["fairness_report"],
            ),
            _evidence_row(
                "govgraph_credit_scoring:v1", "model_card", EVIDENCE_ARTICLES["model_card"]
            ),
        ]
        counts = load_evidence(driver, rows, database=database)
        assert counts == {
            "evidence": 2,
            "about_model_versions": 2,
            "satisfies_obligations": 5,
        }
        assert load_evidence(driver, rows, database=database) == counts

        after = evidence_gap_summary(driver, database=database)
        assert after["obligations_with_evidence"] == 3
        assert after["obligations_without_evidence"] == 1
        by_article = {row["article"]: row for row in after["by_article"]}
        assert by_article[10]["with_evidence"] == 1
        assert by_article[13]["with_evidence"] == 1
        assert by_article[15]["with_evidence"] == 1

        records, _, _ = driver.execute_query(
            _query("evidence_for_article"), database_=database, article=15
        )
        assert {record["evidence_type"] for record in records} == {
            "fairness_report",
            "model_card",
        }
        records, _, _ = driver.execute_query(
            _query("obligations_without_evidence"), database_=database
        )
        assert records[0]["obligations_without_evidence"] == 1
        for name in (
            "obligations_without_evidence",
            "gap_obligations_by_article",
            "evidence_by_model_version",
            "obligations_with_evidence_detail",
        ):
            records, _, _ = driver.execute_query(_query(name), database_=database)
            assert isinstance(records, list), name
        driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)
