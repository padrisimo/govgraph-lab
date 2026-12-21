"""Integration test: catalog snapshot loads idempotently and answers the lineage query."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from feast import FeatureStore

from govgraph.catalog.export import (
    AI_SYSTEM_ID,
    MODEL_OWNER,
    ModelVersion,
    build_snapshot,
    count_catalog,
    load_catalog,
    personal_data_lineage,
)
from govgraph.config import get_settings
from govgraph.features.credit_data import (
    APPLICATION_FEATURES,
    BEHAVIOUR_FEATURES,
    PROCESSED_DIR,
)
from govgraph.features.feast_definitions import build_definitions
from govgraph.graph.neo4j import get_driver

CYPHER_FILE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "govgraph"
    / "graph"
    / "cypher"
    / "phase5_lineage.cypher"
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


@pytest.fixture(scope="module")
def loaded(tmp_path_factory: pytest.TempPathFactory):
    tmp_repo = tmp_path_factory.mktemp("govgraph_feast")
    (tmp_repo / "feature_store.yaml").write_text(
        f"""project: govgraph_it
registry: {tmp_repo / "registry.db"}
provider: local
online_store:
  type: sqlite
  path: {tmp_repo / "online_store.db"}
entity_key_serialization_version: 3
auth:
  type: no_auth
"""
    )
    store = FeatureStore(repo_path=str(tmp_repo))
    store.apply(build_definitions(PROCESSED_DIR))
    features = [f"application_features.{n}" for n in APPLICATION_FEATURES] + [
        f"behaviour_features.{n}" for n in BEHAVIOUR_FEATURES
    ]
    model = ModelVersion(
        id="govgraph_credit_scoring:v1",
        name="govgraph_credit_scoring",
        version=1,
        run_id="it-run",
        feature_service="credit_scoring_v1",
        model_type="LogisticRegression",
        registered_at="2026-12-21T14:26:56+00:00",
        owner=MODEL_OWNER,
        ai_system=AI_SYSTEM_ID,
        features=features,
    )
    snapshot = build_snapshot(store, data_dir=PROCESSED_DIR, model_versions=[model])

    database = get_settings().neo4j_database
    with get_driver() as driver:
        driver.execute_query(
            """
            MATCH (n) WHERE n:AISystem OR n:ModelVersion OR n:Feature OR n:FeatureView
                        OR n:Dataset OR n:Column OR n:Team OR n:DataClass
            DETACH DELETE n
            """,
            database_=database,
        )
        load_catalog(driver, snapshot, database=database)
        yield driver, database, snapshot


def test_catalog_loads_expected_counts_and_is_idempotent(loaded) -> None:
    driver, database, snapshot = loaded
    counts = count_catalog(driver, database)
    assert counts == {
        "teams": 3,
        "datasets": 2,
        "columns": 24,
        "features": 24,
        "feature_views": 2,
        "model_versions": 1,
        "uses_feature": 24,
        "derived_from": 24,
        "owned_by": 2,
        "columns_in_dataset": 24,
    }
    load_catalog(driver, snapshot, database=database)
    assert count_catalog(driver, database) == counts


def test_acceptance_query_answers_personal_data_lineage(loaded) -> None:
    driver, database, _ = loaded
    rows = personal_data_lineage(driver, database=database)
    from_file, _, _ = driver.execute_query(
        _query("personal_data_lineage_and_owners"), database_=database
    )
    assert [dict(row) for row in from_file] == rows
    assert len(rows) == 1
    row = rows[0]
    assert row["model_version"] == "govgraph_credit_scoring:v1"
    assert row["personal_features"] == 24
    assert set(row["source_datasets"]) == {"Credit applications", "Synthetic behavioural history"}
    assert set(row["source_owners"]) == {"Credit Data Team", "Behavioural Data Team"}


def test_every_phase5_cypher_query_runs(loaded) -> None:
    driver, database, _ = loaded
    assert len(_query("personal_data_lineage_and_owners")) > 0
    for name in (
        "personal_data_lineage_and_owners",
        "model_feature_lineage",
        "special_category_features_by_model",
        "dataset_freshness_and_owners",
        "feature_views_and_ttl",
        "untraced_features",
        "model_versions_and_services",
    ):
        records, _, _ = driver.execute_query(_query(name), database_=database)
        assert isinstance(records, list), name
    special, _, _ = driver.execute_query(
        _query("special_category_features_by_model"), database_=database
    )
    assert set(special[0]["special_category_features"]) == {
        "personal_status_sex",
        "foreign_worker",
    }
