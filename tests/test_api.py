"""HTTP tests for Phase 7 API using a real uvicorn server and stubbed model/features."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
import uvicorn

import govgraph.audit.service as service_module
from govgraph.api.app import create_app
from govgraph.audit.service import ApplicantNotFoundError, DecisionService, ModelBundle
from govgraph.ml.train import build_pipeline

TIMESTAMP = "2025-01-01T00:00:00+00:00"


def _bundle() -> ModelBundle:
    rng = np.random.default_rng(0)
    credit = np.concatenate([rng.uniform(5, 45, 40), rng.uniform(55, 95, 40)])
    balance = rng.normal(3000, 500, size=80)
    defaulted = (credit > 50).astype(int)
    df = pd.DataFrame(
        {
            "application_features__credit_amount": credit,
            "behaviour_features__balance": balance,
        }
    )
    pipeline = build_pipeline(df)
    pipeline.fit(df, defaulted)
    return ModelBundle(
        model_version="govgraph_credit_scoring:v9",
        run_id="test",
        pipeline=pipeline,
        feature_columns=list(df.columns),
        feature_service="credit_scoring_v1",
    )


def _snapshot(credit_amount: float) -> dict[str, dict[str, object]]:
    return {
        "application_features__credit_amount": {"value": credit_amount, "timestamp": TIMESTAMP},
        "behaviour_features__balance": {"value": 3000.0, "timestamp": TIMESTAMP},
    }


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _running_server(app) -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    if not server.started:
        raise RuntimeError("uvicorn test server did not start")
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def _call(
    base_url: str, method: str, path: str, body: dict | None = None
) -> tuple[int, dict | list]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read())
            return response.status, payload
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


@pytest.fixture
def api(tmp_path, monkeypatch: pytest.MonkeyPatch):
    bundle = _bundle()
    # Pick a threshold at the model's score for the middle snapshot so it is borderline.
    base = _snapshot(50.0)
    row = pd.DataFrame([{column: base[column]["value"] for column in bundle.feature_columns}])
    middle_score = float(bundle.pipeline.predict_proba(row)[0, 1])
    service = DecisionService(
        db_path=tmp_path / "audit.db",
        threshold=middle_score,
        review_margin=0.01,
        graph_driver_factory=None,
    )
    monkeypatch.setattr(service, "_bundle", lambda model_version: bundle)
    monkeypatch.setattr(service, "_feature_store", lambda: object())

    def fake_snapshot(store, feature_service, applicant_id, columns):
        if applicant_id == "NOPE":
            raise ApplicantNotFoundError(f"No online features found for applicant {applicant_id!r}")
        if applicant_id == "A-BORDER":
            return _snapshot(50.0)
        if applicant_id == "A-HIGH":
            return _snapshot(90.0)
        return _snapshot(10.0)

    monkeypatch.setattr(service_module, "online_feature_snapshot", fake_snapshot)
    app = create_app(service)
    with _running_server(app) as base_url:
        yield base_url


def test_score_review_audit_flow(api: str) -> None:
    status, border = _call(api, "POST", "/score", {"applicant_id": "A-BORDER"})
    assert status == 201
    assert border["outcome"] == "pending_review"
    assert border["model_outcome"] == "declined"
    assert border["routed_to_review"] is True
    assert border["model_version"] == "govgraph_credit_scoring:v9"
    assert border["seq"] == 1
    assert len(border["entry_hash"]) == 64
    assert border["graph_synced"] is True
    assert border["feature_snapshot"]["application_features__credit_amount"] == {
        "value": 50.0,
        "timestamp": TIMESTAMP,
    }
    assert isinstance(border["reason_codes"], list)

    status, high = _call(api, "POST", "/score", {"applicant_id": "A-HIGH", "model_version": "v9"})
    assert status == 201
    assert high["outcome"] == "declined"
    assert high["routed_to_review"] is False
    assert high["reason_codes"]
    assert high["reason_codes"][0]["feature"] == "credit_amount"
    assert high["model_version"] == "govgraph_credit_scoring:v9"

    status, low = _call(api, "POST", "/score", {"applicant_id": "A-LOW"})
    assert status == 201
    assert low["outcome"] == "approved"
    assert low["routed_to_review"] is False

    status, queue = _call(api, "GET", "/review/queue")
    assert status == 200
    assert [row["decision_id"] for row in queue] == [border["decision_id"]]

    status, audit_before = _call(api, "GET", f"/audit/{border['decision_id']}")
    assert status == 200
    assert audit_before["decision"]["feature_snapshot"] == border["feature_snapshot"]
    assert audit_before["decision"]["reason_codes"] == border["reason_codes"]
    assert audit_before["reviews"] == []
    assert audit_before["current_outcome"] == "pending_review"
    assert audit_before["review_status"] == "pending"
    assert audit_before["chain"]["ok"] is True

    decision_id = border["decision_id"]
    status, error = _call(
        api, "POST", f"/review/{decision_id}", {"reviewer": "alice", "action": "override"}
    )
    assert status == 422
    assert "outcome" in error["detail"][0]["msg"]

    status, review = _call(
        api,
        "POST",
        f"/review/{decision_id}",
        {
            "reviewer": "alice",
            "action": "override",
            "outcome": "approved",
            "note": "Income documents verified",
        },
    )
    assert status == 200
    assert review["outcome"] == "approved"
    assert review["model_outcome"] == "declined"
    assert review["seq"] == 4
    assert review["graph_synced"] is True

    status, conflict = _call(
        api, "POST", f"/review/{decision_id}", {"reviewer": "bob", "action": "approve"}
    )
    assert status == 409
    assert "already reviewed" in conflict["detail"]

    status, not_routed = _call(
        api, "POST", f"/review/{high['decision_id']}", {"reviewer": "bob", "action": "approve"}
    )
    assert status == 409
    assert "not routed" in not_routed["detail"]

    status, audit_after = _call(api, "GET", f"/audit/{decision_id}")
    assert status == 200
    assert audit_after["current_outcome"] == "approved"
    assert audit_after["review_status"] == "reviewed"
    assert audit_after["reviews"][0]["reviewer"] == "alice"
    assert audit_after["reviews"][0]["note"] == "Income documents verified"
    assert [entry["kind"] for entry in audit_after["entries"]] == ["decision", "review"]
    assert audit_after["chain"]["ok"] is True

    status, queue = _call(api, "GET", "/review/queue")
    assert status == 200
    assert queue == []

    status, missing = _call(api, "POST", "/score", {"applicant_id": "NOPE"})
    assert status == 404
    assert "No online features" in missing["detail"]
    status, missing_audit = _call(api, "GET", "/audit/does-not-exist")
    assert status == 404
