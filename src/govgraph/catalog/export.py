"""Phase 5: export Feast registry + dataset metadata + model registry into Neo4j.

Run: uv run python -m govgraph.catalog.export   (or `make catalog`)

Sources of truth:
- Feast registry  -> technical metadata: entities, feature views, features, TTL, sources.
- metadata.py     -> business metadata: owners, descriptions, data classifications.
- parquet files   -> freshness (latest event timestamp) and row counts.
- MLflow registry -> model versions, their run and feature service.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from mlflow.tracking import MlflowClient
from neo4j import Driver
from pydantic import BaseModel

from govgraph.catalog import metadata
from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.graph.schema import apply_schema
from govgraph.ml.train import MODEL_NAME

ROOT = Path(__file__).resolve().parents[3]
FEAST_REPO = ROOT / "src" / "govgraph" / "features" / "feast_repo"
DEFAULT_DATA_DIR = ROOT / "data" / "processed"
AI_SYSTEM_ID = "credit_scoring"
MODEL_OWNER = "model_risk_team"

# Acceptance query: which model versions consume personal-data features and who owns the sources?
PERSONAL_DATA_LINEAGE = """
MATCH (m:ModelVersion)-[:USES_FEATURE]->(f:Feature)
      -[:DERIVED_FROM]->(c:Column)-[:IN]->(d:Dataset)-[:OWNED_BY]->(t:Team)
WHERE f.classification IN ['PERSONAL', 'SPECIAL_CATEGORY']
RETURN m.id AS model_version,
       count(DISTINCT f) AS personal_features,
       collect(DISTINCT f.name) AS features,
       collect(DISTINCT d.name) AS source_datasets,
       collect(DISTINCT t.name) AS source_owners
ORDER BY model_version
"""


class Team(BaseModel):
    id: str
    name: str
    description: str


class DataClass(BaseModel):
    name: str
    description: str


class Dataset(BaseModel):
    id: str
    name: str
    description: str
    owner: str
    source: str
    path: str
    row_count: int
    freshness: str
    exported_at: str


class Column(BaseModel):
    id: str
    name: str
    dataset: str
    description: str
    classification: str


class FeatureView(BaseModel):
    name: str
    description: str
    dataset: str
    entities: list[str]
    ttl_days: int


class Feature(BaseModel):
    id: str
    name: str
    feature_view: str
    dtype: str
    description: str
    classification: str
    column: str


class AISystem(BaseModel):
    id: str
    name: str
    description: str


class ModelVersion(BaseModel):
    id: str
    name: str
    version: int
    run_id: str
    feature_service: str
    model_type: str | None
    registered_at: str
    owner: str
    ai_system: str
    features: list[str]


class CatalogSnapshot(BaseModel):
    teams: list[Team]
    data_classes: list[DataClass]
    datasets: list[Dataset]
    columns: list[Column]
    feature_views: list[FeatureView]
    features: list[Feature]
    ai_systems: list[AISystem]
    model_versions: list[ModelVersion]


def _dataset_id_for_source(path: str) -> str:
    filename = Path(path).name
    for dataset in metadata.DATASETS.values():
        if Path(dataset.path).name == filename:
            return dataset.id
    raise ValueError(f"Feast source {path} does not match any dataset in catalog metadata")


def service_feature_ids(store: FeatureStore) -> dict[str, list[str]]:
    """Map each Feast feature service to the feature ids it exposes."""
    return {
        service.name: [
            f"{projection.name}.{field.name}"
            for projection in service.feature_view_projections
            for field in projection.features
        ]
        for service in store.list_feature_services()
    }


def model_feature_ids(run, service: str, services: dict[str, list[str]]) -> list[str]:
    """Feature ids actually used by a run, falling back to its feature service."""
    raw = run.data.params.get("features")
    if raw:
        features = json.loads(raw)
        if not isinstance(features, list):
            raise ValueError(f"Run param 'features' must be a JSON list, got {type(features)}")
        return [str(item) for item in features]
    if service not in services:
        raise ValueError(f"Model version uses unknown feature service {service}")
    return services[service]


def discover_model_versions(
    store: FeatureStore, tracking_uri: str | None = None
) -> list[ModelVersion]:
    """Read registered model versions + their feature usage from MLflow."""
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    client = MlflowClient(tracking_uri=uri)
    services = service_feature_ids(store)
    versions: list[ModelVersion] = []
    registered = client.search_model_versions(f"name='{MODEL_NAME}'")
    for mv in sorted(registered, key=lambda v: int(v.version)):
        run = client.get_run(mv.run_id)
        service = run.data.params.get("feature_service", "credit_scoring_v1")
        features = model_feature_ids(run, service, services)
        versions.append(
            ModelVersion(
                id=f"{mv.name}:v{mv.version}",
                name=mv.name,
                version=int(mv.version),
                run_id=mv.run_id,
                feature_service=service,
                model_type=run.data.params.get("model"),
                registered_at=datetime.fromtimestamp(
                    mv.creation_timestamp / 1000, tz=UTC
                ).isoformat(),
                owner=MODEL_OWNER,
                ai_system=AI_SYSTEM_ID,
                features=features,
            )
        )
    if not versions:
        raise RuntimeError(
            f"No registered model versions named {MODEL_NAME} in {uri}; run `make train` first"
        )
    return versions


def build_snapshot(
    store: FeatureStore,
    data_dir: Path = DEFAULT_DATA_DIR,
    model_versions: list[ModelVersion] | None = None,
    exported_at: datetime | None = None,
) -> CatalogSnapshot:
    """Assemble technical + business metadata into one JSON-serialisable snapshot."""
    errors = metadata.validate_metadata()
    if errors:
        raise ValueError("Catalog metadata is inconsistent: " + "; ".join(errors))

    now_iso = (exported_at or datetime.now(UTC)).isoformat()
    teams = [Team(**t.model_dump()) for t in metadata.TEAMS]
    data_classes = [DataClass(**d.model_dump()) for d in metadata.DATA_CLASSES]

    datasets: list[Dataset] = []
    for spec in metadata.DATASETS.values():
        path = data_dir / Path(spec.path).name
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}; run `make data`")
        timestamps = pd.read_parquet(path, columns=["event_timestamp"])["event_timestamp"]
        spec_dict = spec.model_dump()
        spec_dict.pop("id")
        datasets.append(
            Dataset(
                id=spec.id,
                **spec_dict,
                row_count=len(timestamps),
                freshness=timestamps.max().isoformat(),
                exported_at=now_iso,
            )
        )

    join_keys = {entity.join_key for entity in store.list_entities()}
    feature_views: list[FeatureView] = []
    features: list[Feature] = []
    for view in store.list_feature_views():
        dataset_id = _dataset_id_for_source(view.batch_source.path)
        feature_views.append(
            FeatureView(
                name=view.name,
                description=view.description or "",
                dataset=dataset_id,
                entities=list(view.entities),
                ttl_days=view.ttl.days,
            )
        )
        for field in view.schema:
            if field.name in join_keys:
                continue
            spec = metadata.column_spec(dataset_id, field.name)
            column_id = f"{dataset_id}.{field.name}"
            features.append(
                Feature(
                    id=f"{view.name}.{field.name}",
                    name=field.name,
                    feature_view=view.name,
                    dtype=str(field.dtype),
                    description=spec.description,
                    classification=spec.classification,
                    column=column_id,
                )
            )

    feature_ids = {feature.id for feature in features}
    if model_versions is None:
        model_versions = discover_model_versions(store)
    for version in model_versions:
        unknown = sorted(set(version.features) - feature_ids)
        if unknown:
            raise ValueError(f"Model version {version.id} references unknown features: {unknown}")

    columns = [
        Column(
            id=f"{spec.dataset}.{spec.name}",
            name=spec.name,
            dataset=spec.dataset,
            description=spec.description,
            classification=spec.classification,
        )
        for spec in metadata.COLUMNS.values()
    ]
    ai_systems = [
        AISystem(
            id=AI_SYSTEM_ID,
            name="Credit Scoring System",
            description=(
                "Educational creditworthiness model for a fictional bank; the scenario "
                "treats credit scoring of natural persons as high-risk under the EU AI Act."
            ),
        )
    ]
    return CatalogSnapshot(
        teams=teams,
        data_classes=data_classes,
        datasets=datasets,
        columns=columns,
        feature_views=feature_views,
        features=features,
        ai_systems=ai_systems,
        model_versions=model_versions,
    )


_MERGE_TEAMS = """
UNWIND $rows AS row
MERGE (t:Team {id: row.id})
SET t.name = row.name, t.description = row.description
"""

_MERGE_DATA_CLASSES = """
UNWIND $rows AS row
MERGE (dc:DataClass {name: row.name})
SET dc.description = row.description
"""

_MERGE_DATASETS = """
UNWIND $rows AS row
MERGE (d:Dataset {id: row.id})
SET d.name = row.name,
    d.description = row.description,
    d.source = row.source,
    d.path = row.path,
    d.rowCount = row.row_count,
    d.freshness = row.freshness,
    d.exportedAt = row.exported_at
WITH d, row
MATCH (t:Team {id: row.owner})
MERGE (d)-[:OWNED_BY]->(t)
"""

_MERGE_COLUMNS = """
UNWIND $rows AS row
MERGE (c:Column {id: row.id})
SET c.name = row.name,
    c.dataset = row.dataset,
    c.description = row.description,
    c.classification = row.classification
WITH c, row
MATCH (d:Dataset {id: row.dataset})
MERGE (c)-[:IN]->(d)
WITH c, row
MATCH (dc:DataClass {name: row.classification})
MERGE (c)-[:CLASSIFIED_AS]->(dc)
"""

_MERGE_FEATURE_VIEWS = """
UNWIND $rows AS row
MERGE (fv:FeatureView {name: row.name})
SET fv.description = row.description,
    fv.dataset = row.dataset,
    fv.entities = row.entities,
    fv.ttlDays = row.ttl_days
"""

_MERGE_FEATURES = """
UNWIND $rows AS row
MERGE (f:Feature {id: row.id})
SET f.name = row.name,
    f.featureView = row.feature_view,
    f.dtype = row.dtype,
    f.description = row.description,
    f.classification = row.classification
WITH f, row
MATCH (c:Column {id: row.column})
MERGE (f)-[:DERIVED_FROM]->(c)
WITH f, row
MATCH (fv:FeatureView {name: row.feature_view})
MERGE (fv)-[:CONTAINS]->(f)
WITH f, row
MATCH (dc:DataClass {name: row.classification})
MERGE (f)-[:CLASSIFIED_AS]->(dc)
"""

_MERGE_AI_SYSTEMS = """
UNWIND $rows AS row
MERGE (s:AISystem {id: row.id})
SET s.name = row.name, s.description = row.description
"""

_MERGE_MODEL_VERSIONS = """
UNWIND $rows AS row
MERGE (m:ModelVersion {id: row.id})
SET m.name = row.name,
    m.version = row.version,
    m.runId = row.run_id,
    m.featureService = row.feature_service,
    m.modelType = row.model_type,
    m.registeredAt = row.registered_at,
    m.catalogedAt = row.cataloged_at
WITH m, row
MATCH (s:AISystem {id: row.ai_system})
MERGE (m)-[:VERSION_OF]->(s)
WITH m, row
MATCH (t:Team {id: row.owner})
MERGE (m)-[:OWNED_BY]->(t)
WITH m, row
UNWIND row.features AS feature_id
MATCH (f:Feature {id: feature_id})
MERGE (m)-[:USES_FEATURE]->(f)
"""

_LINK_TRAINED_ON = """
MATCH (m:ModelVersion)-[:USES_FEATURE]->(:Feature)-[:DERIVED_FROM]->(:Column)-[:IN]->(d:Dataset)
MERGE (m)-[:TRAINED_ON]->(d)
"""

_COUNT_CATALOG = """
RETURN
  COUNT { MATCH (t:Team) } AS teams,
  COUNT { MATCH (d:Dataset) } AS datasets,
  COUNT { MATCH (c:Column) } AS columns,
  COUNT { MATCH (f:Feature) } AS features,
  COUNT { MATCH (fv:FeatureView) } AS feature_views,
  COUNT { MATCH (m:ModelVersion) } AS model_versions,
  COUNT { MATCH (:ModelVersion)-[:USES_FEATURE]->(:Feature) } AS uses_feature,
  COUNT { MATCH (:Feature)-[:DERIVED_FROM]->(:Column) } AS derived_from,
  COUNT { MATCH (:Dataset)-[:OWNED_BY]->(:Team) } AS owned_by,
  COUNT { MATCH (:Column)-[:IN]->(:Dataset) } AS columns_in_dataset
"""


def load_catalog(driver: Driver, snapshot: CatalogSnapshot, database: str = "neo4j") -> None:
    """MERGE the snapshot into the operational graph. Idempotent."""
    apply_schema(driver, database)
    exported_at = snapshot.datasets[0].exported_at if snapshot.datasets else ""
    driver.execute_query(
        _MERGE_TEAMS, rows=[t.model_dump() for t in snapshot.teams], database_=database
    )
    driver.execute_query(
        _MERGE_DATA_CLASSES,
        rows=[d.model_dump() for d in snapshot.data_classes],
        database_=database,
    )
    driver.execute_query(
        _MERGE_DATASETS, rows=[d.model_dump() for d in snapshot.datasets], database_=database
    )
    driver.execute_query(
        _MERGE_COLUMNS, rows=[c.model_dump() for c in snapshot.columns], database_=database
    )
    driver.execute_query(
        _MERGE_FEATURE_VIEWS,
        rows=[v.model_dump() for v in snapshot.feature_views],
        database_=database,
    )
    driver.execute_query(
        _MERGE_FEATURES, rows=[f.model_dump() for f in snapshot.features], database_=database
    )
    driver.execute_query(
        _MERGE_AI_SYSTEMS, rows=[s.model_dump() for s in snapshot.ai_systems], database_=database
    )
    driver.execute_query(
        _MERGE_MODEL_VERSIONS,
        rows=[{**m.model_dump(), "cataloged_at": exported_at} for m in snapshot.model_versions],
        database_=database,
    )
    driver.execute_query(_LINK_TRAINED_ON, database_=database)


def count_catalog(driver: Driver, database: str = "neo4j") -> dict[str, int]:
    records, _, _ = driver.execute_query(_COUNT_CATALOG, database_=database)
    return dict(records[0])


def personal_data_lineage(driver: Driver, database: str = "neo4j") -> list[dict]:
    records, _, _ = driver.execute_query(PERSONAL_DATA_LINEAGE, database_=database)
    return [dict(record) for record in records]


def main() -> None:
    store = FeatureStore(repo_path=str(FEAST_REPO))
    snapshot = build_snapshot(store)
    database = get_settings().neo4j_database
    with get_driver() as driver:
        load_catalog(driver, snapshot, database=database)
        counts = count_catalog(driver, database=database)
        rows = personal_data_lineage(driver, database=database)
    print("catalog loaded:", counts)
    for row in rows:
        print(
            f"{row['model_version']}: {row['personal_features']} personal-data features from "
            f"{', '.join(row['source_datasets'])} owned by {', '.join(row['source_owners'])}"
        )


if __name__ == "__main__":
    main()
