"""Unit tests for Phase 7 scoring decisions, review flow and audit reconstruction."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from feast import FeatureStore
from neo4j.exceptions import ServiceUnavailable

import govgraph.audit.service as service_module
from govgraph.audit.service import (
    ApplicantNotFoundError,
    DataPolicyError,
    DecisionNotFoundError,
    DecisionService,
    ModelBundle,
    ReviewConflictError,
    decide,
    online_feature_snapshot,
    require_allowed_data_provenance,
)
from govgraph.features.credit_data import (
    CREDIT_RAW_DIR,
    build_applications,
    generate_behaviour_history,
    parse_german_data,
)
from govgraph.features.feast_definitions import (
    DATA_PROVENANCE_TAG,
    DATA_PROVENANCE_VALUE,
    build_definitions,
)
from govgraph.ml.train import build_pipeline

RAW_DATA = CREDIT_RAW_DIR / "german.data"


@pytest.fixture(scope="module")
def tiny_store(tmp_path_factory: pytest.TempPathFactory) -> tuple[FeatureStore, pd.DataFrame]:
    tmp = tmp_path_factory.mktemp("audit_feast")
    data_dir = tmp / "processed"
    data_dir.mkdir()
    apps = build_applications(parse_german_data(RAW_DATA).head(10), seed=42)
    history = generate_behaviour_history(apps, seed=42)
    apps.to_parquet(data_dir / "applications.parquet", index=False)
    history.to_parquet(data_dir / "behaviour_history.parquet", index=False)
    (tmp / "feature_store.yaml").write_text(
        f"""project: govgraph_audit_test
registry: {tmp / "registry.db"}
provider: local
online_store:
  type: sqlite
  path: {tmp / "online_store.db"}
entity_key_serialization_version: 3
auth:
  type: no_auth
"""
    )
    store = FeatureStore(repo_path=str(tmp))
    store.apply(build_definitions(data_dir))
    store.materialize(
        start_date=history["event_timestamp"].min().to_pydatetime(),
        end_date=history["event_timestamp"].max().to_pydatetime(),
    )
    return store, apps


def _bundle() -> ModelBundle:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "application_features__credit_amount": rng.normal(2000, 500, size=60),
            "behaviour_features__balance": rng.normal(3000, 800, size=60),
            "defaulted": rng.integers(0, 2, size=60),
        }
    )
    features = df.drop(columns="defaulted")
    pipeline = build_pipeline(features)
    pipeline.fit(features, df["defaulted"])
    return ModelBundle(
        model_version="govgraph_credit_scoring:v9",
        run_id="test",
        pipeline=pipeline,
        feature_columns=list(features.columns),
        feature_service="credit_scoring_v1",
    )


def _snapshot(credit_amount: float, balance: float) -> dict[str, dict[str, object]]:
    return {
        "application_features__credit_amount": {
            "value": credit_amount,
            "timestamp": "2025-01-01T00:00:00+00:00",
        },
        "behaviour_features__balance": {
            "value": balance,
            "timestamp": "2024-12-01T00:00:00+00:00",
        },
    }


def test_online_snapshot_has_values_and_source_timestamps(tiny_store) -> None:
    store, apps = tiny_store
    applicant = apps.iloc[0]
    columns = [
        "application_features__age",
        "application_features__credit_amount",
        "behaviour_features__balance",
        "behaviour_features__days_past_due",
    ]
    snapshot = online_feature_snapshot(
        store, "credit_scoring_v1", applicant["applicant_id"], columns
    )

    assert set(snapshot) == set(columns)
    assert snapshot["application_features__age"]["value"] == int(applicant["age"])
    assert (
        snapshot["application_features__age"]["timestamp"]
        == applicant["event_timestamp"].isoformat()
    )
    assert snapshot["application_features__credit_amount"]["value"] == int(
        applicant["credit_amount"]
    )
    assert isinstance(snapshot["behaviour_features__balance"]["value"], float)
    assert snapshot["behaviour_features__balance"]["timestamp"] is not None
    with pytest.raises(ApplicantNotFoundError):
        online_feature_snapshot(store, "credit_scoring_v1", "NOPE", columns)


def test_decide_routes_borderline_to_review_and_auto_decides_otherwise() -> None:
    bundle = _bundle()
    snapshot = _snapshot(2500.0, 2800.0)
    auto_score = float(
        bundle.pipeline.predict_proba(
            pd.DataFrame(
                [
                    {
                        "application_features__credit_amount": 2500.0,
                        "behaviour_features__balance": 2800.0,
                    }
                ]
            )
        )[0, 1]
    )

    borderline = decide(bundle, snapshot, threshold=auto_score, review_margin=0.01)
    assert borderline["score"] == pytest.approx(auto_score)
    assert borderline["model_outcome"] == "declined"
    assert borderline["routed_to_review"] is True
    assert borderline["outcome"] == "pending_review"
    assert borderline["feature_snapshot"] == snapshot
    for code in borderline["reason_codes"]:
        assert set(code) == {"feature", "label", "value", "contribution", "text"}
        assert code["contribution"] > 0

    clear = decide(bundle, snapshot, threshold=min(auto_score + 0.2, 1.0), review_margin=0.01)
    assert clear["routed_to_review"] is False
    assert clear["outcome"] == clear["model_outcome"]


def _pending_payload(decision_id: str, routed: bool = True) -> dict[str, object]:
    return {
        "decision_id": decision_id,
        "applicant_id": "A-0001",
        "model_version": "govgraph_credit_scoring:v2",
        "score": 0.512,
        "threshold": 0.5,
        "review_margin": 0.05,
        "model_outcome": "declined",
        "outcome": "pending_review" if routed else "declined",
        "routed_to_review": routed,
        "feature_snapshot": _snapshot(2500.0, 2800.0),
        "reason_codes": [{"feature": "credit_amount", "text": "Credit amount (DM) = 2500"}],
    }


def test_review_approve_override_queue_and_audit(tmp_path: Path) -> None:
    service = DecisionService(db_path=tmp_path / "audit.db", graph_driver_factory=None)
    service.log.append("d-pending", "decision", _pending_payload("d-pending"))
    service.log.append("d-auto", "decision", _pending_payload("d-auto", routed=False))

    queue = service.pending_reviews()
    assert [row["decision_id"] for row in queue] == ["d-pending"]

    with pytest.raises(ReviewConflictError, match="not routed"):
        service.review("d-auto", "alice", "approve")
    with pytest.raises(ValueError, match="Override requires"):
        service.review("d-pending", "alice", "override")
    with pytest.raises(DecisionNotFoundError):
        service.review("missing", "alice", "approve")

    review = service.review(
        "d-pending", "Alice", "override", outcome="approved", note="Documents verified"
    )
    assert review["reviewer"] == "Alice"
    assert review["model_outcome"] == "declined"
    assert review["outcome"] == "approved"
    assert review["seq"] == 3
    assert service.pending_reviews() == []
    with pytest.raises(ReviewConflictError, match="already reviewed"):
        service.review("d-pending", "bob", "approve")

    audit = service.audit("d-pending")
    decision = audit["decision"]
    assert decision["feature_snapshot"]["application_features__credit_amount"]["value"] == 2500.0
    assert decision["model_version"] == "govgraph_credit_scoring:v2"
    assert decision["reason_codes"][0]["feature"] == "credit_amount"
    assert audit["reviews"][0]["reviewer"] == "Alice"
    assert audit["reviews"][0]["note"] == "Documents verified"
    assert audit["current_outcome"] == "approved"
    assert audit["review_status"] == "reviewed"
    assert len(audit["entries"]) == 2
    assert audit["chain"]["ok"] is True
    with pytest.raises(DecisionNotFoundError):
        service.audit("missing")


def test_review_approve_keeps_model_outcome(tmp_path: Path) -> None:
    service = DecisionService(db_path=tmp_path / "audit.db", graph_driver_factory=None)
    service.log.append("d1", "decision", _pending_payload("d1"))
    review = service.review("d1", "bob", "approve", note="Agree with model")
    assert review["action"] == "approve"
    assert review["outcome"] == "declined"
    audit = service.audit("d1")
    assert audit["current_outcome"] == "declined"
    assert audit["reviews"][0]["action"] == "approve"


def test_data_provenance_guard_requires_declared_public_or_synthetic() -> None:
    class _Store:
        def __init__(self, tags: dict[str, str]) -> None:
            self.tags = tags

        def get_feature_service(self, name: str) -> SimpleNamespace:
            return SimpleNamespace(tags=self.tags)

    require_allowed_data_provenance(
        _Store({DATA_PROVENANCE_TAG: DATA_PROVENANCE_VALUE}), "credit_scoring_v1"
    )
    with pytest.raises(DataPolicyError, match="must declare"):
        require_allowed_data_provenance(_Store({}), "credit_scoring_v1")
    with pytest.raises(DataPolicyError, match="never real personal data"):
        require_allowed_data_provenance(_Store({DATA_PROVENANCE_TAG: "real"}), "credit_scoring_v1")


def test_graph_failure_keeps_decision_and_review_in_audit_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = DecisionService(
        db_path=tmp_path / "audit.db",
        graph_driver_factory=lambda: nullcontext(object()),
    )
    bundle = _bundle()
    monkeypatch.setattr(service, "_bundle", lambda model_version: bundle)
    monkeypatch.setattr(service, "_feature_store", lambda: object())
    monkeypatch.setattr(
        service_module,
        "online_feature_snapshot",
        lambda *args: _snapshot(2500.0, 2800.0),
    )

    def boom(driver: object, **kwargs: object) -> None:
        raise ServiceUnavailable("neo4j down")

    monkeypatch.setattr(service_module, "record_decision", boom)
    result = service.score("A-0001")
    assert result["graph_synced"] is False
    audit = service.audit(str(result["decision_id"]))
    assert audit["chain"]["ok"] is True
    assert audit["decision"]["applicant_id"] == "A-0001"

    service.log.append("d-review", "decision", _pending_payload("d-review"))
    monkeypatch.setattr(service_module, "record_review", boom)
    review = service.review("d-review", "alice", "approve")
    assert review["graph_synced"] is False
    assert service.audit("d-review")["reviews"][0]["reviewer"] == "alice"
