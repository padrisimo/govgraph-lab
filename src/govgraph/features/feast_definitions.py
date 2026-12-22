"""Feast definitions for the credit-scoring feature store.

Imported by `feast_repo/features.py` for the CLI and by the training script for
programmatic apply. Data paths can be redirected with GOVGRAPH_DATA_DIR for tests.
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureService, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

from govgraph.features.credit_data import (
    APPLICATION_FEATURES,
    BEHAVIOUR_FEATURES,
    NUMERIC_FEATURES,
    ROOT,
)

DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DATA_PROVENANCE_TAG = "govgraph.data_provenance"
DATA_PROVENANCE_VALUE = "public-or-synthetic"

# 10 years: the teaching data lives in 2025 while tests run later, so a short TTL
# would expire every online lookup. Real systems would use weeks/months.
TTL = timedelta(days=3650)


def data_dir() -> Path:
    return Path(os.environ.get("GOVGRAPH_DATA_DIR", DEFAULT_DATA_DIR))


def build_definitions(data_path: Path | None = None) -> list[object]:
    base = data_path or data_dir()
    applicant = Entity(
        name="applicant",
        join_keys=["applicant_id"],
        value_type=ValueType.STRING,
        description="Credit applicant (synthetic id A-0001..A-1000)",
    )
    application_source = FileSource(
        name="applications_source",
        path=str(base / "applications.parquet"),
        timestamp_field="event_timestamp",
    )
    application_schema = [
        Field(name=name, dtype=Int64 if name in NUMERIC_FEATURES else String)
        for name in APPLICATION_FEATURES
    ]
    application_features = FeatureView(
        name="application_features",
        entities=[applicant],
        ttl=TTL,
        source=application_source,
        schema=application_schema,
        description="Attributes declared at application time (UCI German Credit)",
    )

    behaviour_source = FileSource(
        name="behaviour_source",
        path=str(base / "behaviour_history.parquet"),
        timestamp_field="event_timestamp",
    )
    behaviour_schema = [
        Field(name=name, dtype=Float64 if name in {"balance", "credit_utilization"} else Int64)
        for name in BEHAVIOUR_FEATURES
    ]
    behaviour_features = FeatureView(
        name="behaviour_features",
        entities=[applicant],
        ttl=TTL,
        source=behaviour_source,
        schema=behaviour_schema,
        description="Monthly synthetic balances/transactions (point-in-time join)",
    )

    service = FeatureService(
        name="credit_scoring_v1",
        features=[application_features, behaviour_features],
        description="All features used by the Phase 4 credit model",
        tags={DATA_PROVENANCE_TAG: DATA_PROVENANCE_VALUE},
    )
    return [
        applicant,
        application_source,
        application_features,
        behaviour_source,
        behaviour_features,
        service,
    ]
