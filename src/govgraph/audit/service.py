"""Phase 7: scoring decisions, human review and audit reconstruction.

The hash-chained SQLite log is the source of truth; Neo4j holds a derived Decision/Person
view for graph queries and the Phase 8 agent.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from feast import FeatureStore
from mlflow.entities.model_registry import ModelVersion
from mlflow.tracking import MlflowClient
from neo4j import Driver
from neo4j.exceptions import DriverError, Neo4jError
from sklearn.pipeline import Pipeline

from govgraph.audit.chain import DEFAULT_DB_PATH, AuditLog, verify_chain
from govgraph.audit.graph import record_decision, record_review
from govgraph.catalog.export import model_feature_ids, service_feature_ids
from govgraph.features.credit_data import ROOT
from govgraph.features.feast_definitions import DATA_PROVENANCE_TAG, DATA_PROVENANCE_VALUE
from govgraph.graph.neo4j import get_driver
from govgraph.ml.explain import (
    decline_reason_codes,
    local_shap_contributions,
    simple_feature_name,
)
from govgraph.ml.train import FEAST_REPO, MODEL_NAME

THRESHOLD = 0.5
REVIEW_MARGIN = 0.05
REASON_COUNT = 3
FIELD_PRESENT = 1  # Feast ServingService_pb2.FieldStatus.PRESENT
DECISION_OUTCOMES = ("approved", "declined")

logger = logging.getLogger(__name__)


class ModelVersionNotFoundError(LookupError):
    pass


class DataPolicyError(RuntimeError):
    pass


class ApplicantNotFoundError(LookupError):
    pass


class DecisionNotFoundError(LookupError):
    pass


class ReviewConflictError(ValueError):
    pass


@dataclass(frozen=True)
class ModelBundle:
    model_version: str
    run_id: str
    pipeline: Pipeline
    feature_columns: list[str]
    feature_service: str


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")


def resolve_model_version(client: MlflowClient, requested: str | None) -> ModelVersion:
    versions = sorted(
        client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)
    )
    if not versions:
        raise RuntimeError(f"No registered model versions named {MODEL_NAME}; run `make train`")
    if requested is None:
        return versions[-1]
    raw = requested.strip()
    if raw.startswith(f"{MODEL_NAME}:v"):
        raw = raw.split(":v", 1)[1]
    elif raw.startswith("v"):
        raw = raw[1:]
    try:
        number = int(raw)
    except ValueError as exc:
        raise ModelVersionNotFoundError(f"Unknown model version: {requested!r}") from exc
    for mv in versions:
        if int(mv.version) == number:
            return mv
    raise ModelVersionNotFoundError(f"Unknown model version: {requested!r}")


def require_allowed_data_provenance(store: FeatureStore, feature_service: str) -> None:
    """Refuse to log feature snapshots from a service not declared public/synthetic."""
    service = store.get_feature_service(feature_service)
    tags = getattr(service, "tags", None) or {}
    provenance = tags.get(DATA_PROVENANCE_TAG)
    if provenance != DATA_PROVENANCE_VALUE:
        raise DataPolicyError(
            f"Feature service {feature_service!r} must declare "
            f"{DATA_PROVENANCE_TAG}={DATA_PROVENANCE_VALUE!r} (got {provenance!r}); "
            "this lab only allows public or synthetic data, never real personal data."
        )


def load_model_bundle(
    store: FeatureStore,
    mv: ModelVersion,
    client: MlflowClient,
    tracking: str | None = None,
) -> ModelBundle:
    uri = tracking or tracking_uri()
    mlflow.set_tracking_uri(uri)
    run = client.get_run(mv.run_id)
    feature_service = run.data.params.get("feature_service", "credit_scoring_v1")
    require_allowed_data_provenance(store, feature_service)
    feature_ids = model_feature_ids(run, feature_service, service_feature_ids(store))
    columns = [feature_id.replace(".", "__", 1) for feature_id in feature_ids]
    pipeline = mlflow.sklearn.load_model(f"runs:/{mv.run_id}/model")
    return ModelBundle(
        model_version=f"{mv.name}:v{mv.version}",
        run_id=mv.run_id,
        pipeline=pipeline,
        feature_columns=columns,
        feature_service=feature_service,
    )


def _python_value(value: object) -> object:
    return value.item() if hasattr(value, "item") else value


def online_feature_snapshot(
    store: FeatureStore,
    feature_service: str,
    applicant_id: str,
    columns: list[str],
) -> dict[str, dict[str, object]]:
    """Values + source event timestamps for the features the model uses."""
    service = store.get_feature_service(feature_service)
    response = store.get_online_features(
        features=service,
        entity_rows=[{"applicant_id": applicant_id}],
        full_feature_names=True,
    )
    values = response.to_dict()
    names = list(response.proto.metadata.feature_names.val)
    proto_results = list(response.proto.results)
    by_name = dict(zip(names, proto_results, strict=True))
    snapshot: dict[str, dict[str, object]] = {}
    for column in columns:
        if column not in by_name or not values.get(column) or values[column][0] is None:
            raise ApplicantNotFoundError(f"No online features found for applicant {applicant_id!r}")
        result = by_name[column]
        if not result.statuses or result.statuses[0] != FIELD_PRESENT:
            raise ApplicantNotFoundError(f"No online features found for applicant {applicant_id!r}")
        event_ts = result.event_timestamps[0] if result.event_timestamps else None
        timestamp = (
            datetime.fromtimestamp(event_ts.seconds, tz=UTC).isoformat()
            if event_ts is not None
            else None
        )
        snapshot[column] = {
            "value": _python_value(values[column][0]),
            "timestamp": timestamp,
        }
    return snapshot


def decide(
    bundle: ModelBundle,
    feature_snapshot: dict[str, dict[str, object]],
    threshold: float = THRESHOLD,
    review_margin: float = REVIEW_MARGIN,
) -> dict[str, object]:
    """Score one snapshot; borderline scores within review_margin go to human review."""
    row = pd.DataFrame(
        [{column: feature_snapshot[column]["value"] for column in bundle.feature_columns}]
    )
    score = float(bundle.pipeline.predict_proba(row)[0, 1])
    contributions = local_shap_contributions(bundle.pipeline, row)
    feature_values = {
        simple_feature_name(column): feature_snapshot[column]["value"]
        for column in bundle.feature_columns
    }
    reason_codes = decline_reason_codes(feature_values, contributions.iloc[0], top_n=REASON_COUNT)
    model_outcome = "declined" if score >= threshold else "approved"
    routed_to_review = abs(score - threshold) <= review_margin
    outcome = "pending_review" if routed_to_review else model_outcome
    return {
        "model_version": bundle.model_version,
        "score": score,
        "threshold": threshold,
        "review_margin": review_margin,
        "model_outcome": model_outcome,
        "outcome": outcome,
        "routed_to_review": routed_to_review,
        "feature_snapshot": feature_snapshot,
        "reason_codes": reason_codes,
    }


class DecisionService:
    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        tracking: str | None = None,
        feast_repo: Path = FEAST_REPO,
        threshold: float = THRESHOLD,
        review_margin: float = REVIEW_MARGIN,
        graph_driver_factory: Callable[[], AbstractContextManager] | None = get_driver,
    ):
        self.db_path = Path(db_path)
        self.tracking = tracking or tracking_uri()
        self.feast_repo = Path(feast_repo)
        self.threshold = threshold
        self.review_margin = review_margin
        self._graph_driver_factory = graph_driver_factory
        self._audit_log: AuditLog | None = None
        self._store: FeatureStore | None = None
        self._bundles: dict[str, ModelBundle] = {}

    @property
    def log(self) -> AuditLog:
        if self._audit_log is None:
            self._audit_log = AuditLog(self.db_path)
        return self._audit_log

    def _feature_store(self) -> FeatureStore:
        if self._store is None:
            self._store = FeatureStore(repo_path=str(self.feast_repo))
        return self._store

    def _bundle(self, model_version: str | None) -> ModelBundle:
        store = self._feature_store()
        client = MlflowClient(tracking_uri=self.tracking)
        mv = resolve_model_version(client, model_version)
        version_id = f"{mv.name}:v{mv.version}"
        if version_id not in self._bundles:
            self._bundles[version_id] = load_model_bundle(store, mv, client, self.tracking)
        return self._bundles[version_id]

    def _graph_write(self, action: Callable[[Driver], None]) -> bool:
        if self._graph_driver_factory is None:
            return True
        try:
            with self._graph_driver_factory() as driver:
                if driver is not None:
                    action(driver)
        except (DriverError, Neo4jError, OSError) as exc:
            logger.warning(
                "Neo4j projection failed (%s); the audit chain is the source of truth. "
                "Run `make sync-graph` to reconcile.",
                exc,
            )
            return False
        return True

    def score(self, applicant_id: str, model_version: str | None = None) -> dict[str, object]:
        bundle = self._bundle(model_version)
        snapshot = online_feature_snapshot(
            self._feature_store(),
            bundle.feature_service,
            applicant_id,
            bundle.feature_columns,
        )
        decision = decide(bundle, snapshot, self.threshold, self.review_margin)
        decision_id = str(uuid.uuid4())
        payload = {"decision_id": decision_id, "applicant_id": applicant_id, **decision}
        entry = self.log.append(decision_id, "decision", payload)
        graph_synced = self._graph_write(
            lambda driver: record_decision(
                driver,
                decision_id=decision_id,
                applicant_id=applicant_id,
                model_version=str(decision["model_version"]),
                score=float(decision["score"]),
                threshold=self.threshold,
                review_margin=self.review_margin,
                model_outcome=str(decision["model_outcome"]),
                outcome=str(decision["outcome"]),
                routed_to_review=bool(decision["routed_to_review"]),
                recorded_at=str(entry["recorded_at"]),
                feature_snapshot=snapshot,
                reason_codes=decision["reason_codes"],  # type: ignore[arg-type]
                audit_seq=int(entry["seq"]),
                entry_hash=str(entry["entry_hash"]),
            )
        )
        return {
            **payload,
            "recorded_at": entry["recorded_at"],
            "seq": entry["seq"],
            "entry_hash": entry["entry_hash"],
            "graph_synced": graph_synced,
        }

    def review(
        self,
        decision_id: str,
        reviewer: str,
        action: str,
        outcome: str | None = None,
        note: str | None = None,
    ) -> dict[str, object]:
        entries = self.log.entries_for(decision_id)
        decision_entries = [entry for entry in entries if entry["kind"] == "decision"]
        if not decision_entries:
            raise DecisionNotFoundError(f"Unknown decision: {decision_id}")
        decision = decision_entries[0]["payload"]
        assert isinstance(decision, dict)
        if not decision.get("routed_to_review"):
            raise ReviewConflictError("Decision was not routed to human review")
        if any(entry["kind"] == "review" for entry in entries):
            raise ReviewConflictError("Decision was already reviewed")
        reviewer_clean = reviewer.strip()
        if not reviewer_clean:
            raise ValueError("Reviewer name is required")
        model_outcome = str(decision["model_outcome"])
        if action == "approve":
            final_outcome = model_outcome
        elif action == "override":
            if outcome not in DECISION_OUTCOMES:
                raise ValueError("Override requires outcome 'approved' or 'declined'")
            final_outcome = outcome
        else:
            raise ValueError("Review action must be 'approve' or 'override'")
        review_payload = {
            "decision_id": decision_id,
            "reviewer": reviewer_clean,
            "action": action,
            "model_outcome": model_outcome,
            "outcome": final_outcome,
            "note": note,
        }
        entry = self.log.append(decision_id, "review", review_payload)
        graph_synced = self._graph_write(
            lambda driver: record_review(
                driver,
                decision_id=decision_id,
                reviewer=reviewer_clean,
                action=action,
                outcome=final_outcome,
                note=note,
                reviewed_at=str(entry["recorded_at"]),
            )
        )
        return {
            **review_payload,
            "recorded_at": entry["recorded_at"],
            "seq": entry["seq"],
            "entry_hash": entry["entry_hash"],
            "graph_synced": graph_synced,
        }

    def pending_reviews(self) -> list[dict[str, object]]:
        decisions: dict[str, dict[str, object]] = {}
        reviewed: set[str] = set()
        for entry in self.log.entries():
            if entry["kind"] == "decision":
                payload = entry["payload"]
                assert isinstance(payload, dict)
                decisions[str(entry["decision_id"])] = {
                    **payload,
                    "recorded_at": entry["recorded_at"],
                }
            elif entry["kind"] == "review":
                reviewed.add(str(entry["decision_id"]))
        pending = [
            decision
            for decision_id, decision in decisions.items()
            if decision_id not in reviewed
            and decision.get("routed_to_review")
            and decision.get("outcome") == "pending_review"
        ]
        return sorted(pending, key=lambda item: str(item["recorded_at"]))

    def audit(self, decision_id: str) -> dict[str, object]:
        entries = self.log.entries_for(decision_id)
        if not entries:
            raise DecisionNotFoundError(f"Unknown decision: {decision_id}")
        decision_entry = entries[0]
        if decision_entry["kind"] != "decision":
            raise DecisionNotFoundError(f"Unknown decision: {decision_id}")
        decision = decision_entry["payload"]
        assert isinstance(decision, dict)
        reviews = [
            {
                "seq": entry["seq"],
                "recorded_at": entry["recorded_at"],
                **entry["payload"],  # type: ignore[dict-item]
            }
            for entry in entries
            if entry["kind"] == "review"
        ]
        if reviews:
            current_outcome = str(reviews[-1]["outcome"])
            review_status = "reviewed"
        elif decision.get("routed_to_review"):
            current_outcome = "pending_review"
            review_status = "pending"
        else:
            current_outcome = str(decision.get("outcome"))
            review_status = None
        return {
            "decision_id": decision_id,
            "decision": decision,
            "recorded_at": decision_entry["recorded_at"],
            "reviews": reviews,
            "current_outcome": current_outcome,
            "review_status": review_status,
            "entries": [
                {
                    "seq": entry["seq"],
                    "kind": entry["kind"],
                    "recorded_at": entry["recorded_at"],
                    "prev_hash": entry["prev_hash"],
                    "entry_hash": entry["entry_hash"],
                }
                for entry in entries
            ],
            "chain": verify_chain(self.db_path),
        }
