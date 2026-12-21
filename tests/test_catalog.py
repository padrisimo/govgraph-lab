"""Unit tests for the Phase 5 catalog metadata and snapshot lineage."""

from __future__ import annotations

import pytest
from feast import FeatureStore

from govgraph.catalog.export import (
    AI_SYSTEM_ID,
    MODEL_OWNER,
    ModelVersion,
    build_snapshot,
    model_feature_ids,
)
from govgraph.catalog.metadata import (
    COLUMNS,
    DATASETS,
    TEAMS,
    VALID_CLASSIFICATIONS,
    validate_metadata,
)
from govgraph.features.credit_data import (
    APPLICATION_FEATURES,
    BEHAVIOUR_FEATURES,
    CREDIT_RAW_DIR,
    build_applications,
    generate_behaviour_history,
    parse_german_data,
)
from govgraph.features.feast_definitions import build_definitions

RAW_DATA = CREDIT_RAW_DIR / "german.data"
N_TEST_APPS = 20


def _temp_data_and_store(tmp_path):
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    apps = build_applications(parse_german_data(RAW_DATA).head(N_TEST_APPS), seed=42)
    history = generate_behaviour_history(apps, seed=42)
    apps.to_parquet(data_dir / "applications.parquet", index=False)
    history.to_parquet(data_dir / "behaviour_history.parquet", index=False)
    repo = tmp_path / "feast_repo"
    repo.mkdir()
    (repo / "feature_store.yaml").write_text(
        f"""project: govgraph_test
registry: {tmp_path / "registry.db"}
provider: local
online_store:
  type: sqlite
  path: {tmp_path / "online_store.db"}
entity_key_serialization_version: 3
auth:
  type: no_auth
"""
    )
    store = FeatureStore(repo_path=str(repo))
    store.apply(build_definitions(data_dir))
    return store, data_dir, apps, history


def _model_version(features: list[str], version: int = 1) -> ModelVersion:
    return ModelVersion(
        id=f"govgraph_credit_scoring:v{version}",
        name="govgraph_credit_scoring",
        version=version,
        run_id="run1",
        feature_service="credit_scoring_v1",
        model_type="LogisticRegression",
        registered_at="2026-12-21T14:26:56+00:00",
        owner=MODEL_OWNER,
        ai_system=AI_SYSTEM_ID,
        features=features,
    )


def test_metadata_is_complete_and_consistent() -> None:
    assert validate_metadata() == []
    assert len(COLUMNS) == len(APPLICATION_FEATURES) + len(BEHAVIOUR_FEATURES) == 24
    for (dataset, name), spec in COLUMNS.items():
        assert spec.dataset == dataset
        assert spec.name == name
        assert spec.classification in VALID_CLASSIFICATIONS
        assert spec.description.strip()
    special = {spec.name for spec in COLUMNS.values() if spec.classification == "SPECIAL_CATEGORY"}
    assert special == {"personal_status_sex", "foreign_worker"}
    team_ids = {team.id for team in TEAMS}
    assert all(dataset.owner in team_ids for dataset in DATASETS.values())


def test_snapshot_carries_feast_metadata_lineage_and_freshness(tmp_path) -> None:
    store, data_dir, apps, history = _temp_data_and_store(tmp_path)
    features_v1 = [f"application_features.{n}" for n in APPLICATION_FEATURES] + [
        f"behaviour_features.{n}" for n in BEHAVIOUR_FEATURES
    ]
    snapshot = build_snapshot(
        store, data_dir=data_dir, model_versions=[_model_version(features_v1)]
    )

    assert len(snapshot.features) == 24
    assert {fv.name for fv in snapshot.feature_views} == {
        "application_features",
        "behaviour_features",
    }
    assert all(fv.ttl_days == 3650 for fv in snapshot.feature_views)

    by_dataset = {d.id: d for d in snapshot.datasets}
    assert by_dataset["applications"].row_count == len(apps)
    assert by_dataset["applications"].freshness == apps["event_timestamp"].max().isoformat()
    assert by_dataset["behaviour_history"].row_count == len(history)
    assert by_dataset["behaviour_history"].freshness == history["event_timestamp"].max().isoformat()
    assert by_dataset["applications"].owner == DATASETS["applications"].owner

    features = {f.name: f for f in snapshot.features}
    assert features["personal_status_sex"].classification == "SPECIAL_CATEGORY"
    assert features["foreign_worker"].classification == "SPECIAL_CATEGORY"
    assert features["age"].classification == "PERSONAL"
    assert features["balance"].column == "behaviour_history.balance"
    assert features["age"].column == "applications.age"
    assert snapshot.model_versions[0].features == features_v1


def test_snapshot_rejects_model_referencing_unknown_feature(tmp_path) -> None:
    store, data_dir, _, _ = _temp_data_and_store(tmp_path)
    bad = _model_version(["application_features.does_not_exist"], version=9)
    with pytest.raises(ValueError, match="unknown features"):
        build_snapshot(store, data_dir=data_dir, model_versions=[bad])


def test_model_feature_ids_prefers_run_features_param_over_service() -> None:
    from types import SimpleNamespace

    run = SimpleNamespace(data=SimpleNamespace(params={"features": '["application_features.age"]'}))
    services = {"credit_scoring_v1": ["application_features.age", "behaviour_features.balance"]}
    assert model_feature_ids(run, "credit_scoring_v1", services) == ["application_features.age"]
    fallback = SimpleNamespace(data=SimpleNamespace(params={}))
    assert (
        model_feature_ids(fallback, "credit_scoring_v1", services) == services["credit_scoring_v1"]
    )
