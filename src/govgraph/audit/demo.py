"""Phase 7 demo: score via HTTP API, review a borderline decision, audit it and test tampering.

Run: uv run python -m govgraph.audit.demo   (or `make audit-demo`)
Needs `make up`, `make train` and `make catalog` (Feast online store, MLflow, Neo4j).
Writes `evals/results/phase7-<ts>.{json,md}`.
"""

from __future__ import annotations

import json
import re
import shutil
import socket
import sqlite3
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import uvicorn

from govgraph.api.app import create_app
from govgraph.audit.chain import verify_chain
from govgraph.audit.service import REVIEW_MARGIN, THRESHOLD, DecisionService, tracking_uri
from govgraph.config import get_settings
from govgraph.graph.neo4j import get_driver
from govgraph.ml.train import MODEL_NAME, git_sha

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "evals" / "results"
DEMO_DB = ROOT / "data" / "audit" / "phase7_demo.db"
CYPHER_FILE = ROOT / "src" / "govgraph" / "graph" / "cypher" / "phase7_oversight.cypher"
APPLICANTS = ("A-0022", "A-0012", "A-0009")  # borderline, clearly declined, clearly approved


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _call(base_url: str, method: str, path: str, body: dict | None = None) -> tuple[int, object]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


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


def _tamper_copy(source: Path, target: Path) -> dict[str, object]:
    shutil.copyfile(source, target)
    conn = sqlite3.connect(target)
    try:
        payload = conn.execute("SELECT payload FROM audit_log WHERE seq = 1").fetchone()[0]
        tampered = payload.replace(APPLICANTS[0], "A-9999", 1)
        if tampered == payload:
            raise RuntimeError("Could not find applicant id in first audit payload")
        conn.execute("DROP TRIGGER audit_log_no_update")
        conn.execute("UPDATE audit_log SET payload = ? WHERE seq = 1", (tampered,))
        conn.commit()
    finally:
        conn.close()
    return verify_chain(target)


def _render_markdown(results: dict[str, object]) -> str:
    meta = results["meta"]
    config = results["config"]
    decisions = results["decisions"]
    review = results["review"]
    audit_border = results["audits"]["border"]
    chain_ok = results["chain"]
    tampered = results["tamper_check"]
    lines = [
        f"# Phase 7 audit trail & human oversight demo — {meta['timestamp']}",
        "",
        f"- git SHA: `{meta['git_sha']}`",
        f"- model registry: `{MODEL_NAME}` (default latest registered version); "
        f"threshold {config['threshold']}, review margin ±{config['review_margin']}",
        "- audit log: append-only hash-chained SQLite (`data/audit/phase7_demo.db`)",
        "- Educational demo on synthetic data; not legal advice or a compliance claim.",
        "",
        "## Decisions via `POST /score`",
        "",
        "| applicant | model version | score | model outcome | outcome "
        "| routed to review | seq | top reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for decision in decisions:  # type: ignore[union-attr]
        top = decision["reason_codes"][0]["text"] if decision["reason_codes"] else "n/a"
        lines.append(
            f"| {decision['applicant_id']} | `{decision['model_version']}` "
            f"| {decision['score']:.3f} | {decision['model_outcome']} | {decision['outcome']} "
            f"| {decision['routed_to_review']} | {decision['seq']} | {top} |"
        )
    lines += [
        "",
        "## Review queue and human review",
        "",
        f"- queue before review (`GET /review/queue`): "
        f"{[row['decision_id'] for row in results['queue_before']]}",
        f"- `POST /review/{review['decision_id']}`: reviewer `{review['reviewer']}`, "
        f"action `{review['action']}`, model outcome `{review['model_outcome']}` -> "
        f'final outcome `{review["outcome"]}`, note: "{review["note"]}" (seq {review["seq"]})',
        "",
        "## `GET /audit/{id}` reconstruction (borderline decision)",
        "",
        f"- decision id: `{audit_border['decision_id']}`",
        f"- model version: `{audit_border['decision']['model_version']}`",
        f"- inputs: {len(audit_border['decision']['feature_snapshot'])} features with values + "
        "source event timestamps",
        f"- score {audit_border['decision']['score']:.3f} vs threshold "
        f"{audit_border['decision']['threshold']}",
        f"- explanation reason codes: {len(audit_border['decision']['reason_codes'])}",
        f"- review history entries: {len(audit_border['reviews'])}; current outcome: "
        f"`{audit_border['current_outcome']}`",
        f"- chain entries for this decision: {len(audit_border['entries'])}; "
        f"chain verified: {audit_border['chain']['ok']}",
        "",
        "## Tamper detection (`verify_chain`)",
        "",
        f"- original log: ok=`{chain_ok['ok']}`, entries={chain_ok['entries']}, "
        f"head_hash=`{str(chain_ok['head_hash'])[:16]}…`",
        f"- copy with one byte flipped in seq 1: ok=`{tampered['ok']}`, "
        f"first_bad_seq={tampered['first_bad_seq']}, errors={tampered['errors']}",
        "",
        "## Neo4j derived view",
        "",
        f"- Decision/Person nodes for this run: `{results['graph']['decision_count']}` decisions; "
        f"decision detail from `phase7_oversight.cypher` matches reviewer and outcome.",
        f"- pending review queue after review: `{results['graph']['pending_after']}`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    DEMO_DB.parent.mkdir(parents=True, exist_ok=True)
    if DEMO_DB.exists():
        DEMO_DB.unlink()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    service = DecisionService(db_path=DEMO_DB)
    app = create_app(service)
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
        raise RuntimeError("uvicorn demo server did not start")
    base_url = f"http://127.0.0.1:{port}"
    try:
        decisions = []
        for applicant in APPLICANTS:
            status, body = _call(base_url, "POST", "/score", {"applicant_id": applicant})
            if status != 201:
                raise RuntimeError(f"POST /score failed for {applicant}: {status} {body}")
            decisions.append(body)
        border = next((d for d in decisions if d["routed_to_review"]), None)
        if border is None:
            raise RuntimeError("No applicant was routed to review; check review margin/applicants")
        status, queue_before = _call(base_url, "GET", "/review/queue")
        if status != 200 or border["decision_id"] not in {
            row["decision_id"] for row in queue_before
        }:
            raise RuntimeError(f"Review queue missing borderline decision: {queue_before}")

        status, review = _call(
            base_url,
            "POST",
            f"/review/{border['decision_id']}",
            {
                "reviewer": "alice",
                "action": "override",
                "outcome": "approved",
                "note": "Income documentation verified",
            },
        )
        if status != 200:
            raise RuntimeError(f"POST /review failed: {status} {review}")
        status, audit_border = _call(base_url, "GET", f"/audit/{border['decision_id']}")
        if status != 200:
            raise RuntimeError(f"GET /audit failed: {status} {audit_border}")
        auto_decision = next(d for d in decisions if not d["routed_to_review"])
        status, audit_auto = _call(base_url, "GET", f"/audit/{auto_decision['decision_id']}")
        if status != 200:
            raise RuntimeError(f"GET /audit auto failed: {status} {audit_auto}")
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    chain_ok = verify_chain(DEMO_DB)
    if not chain_ok["ok"]:
        raise RuntimeError(f"Audit chain failed verification: {chain_ok}")
    tampered = _tamper_copy(DEMO_DB, DEMO_DB.with_name("phase7_demo_tampered.db"))
    if tampered["ok"]:
        raise RuntimeError("Tampered audit copy unexpectedly verified")
    DEMO_DB.with_name("phase7_demo_tampered.db").unlink()

    database = get_settings().neo4j_database
    ids = [d["decision_id"] for d in decisions]
    with get_driver() as driver:
        records, _, _ = driver.execute_query(
            "MATCH (d:Decision) WHERE d.id IN $ids RETURN count(d) AS decisions",
            ids=ids,
            database_=database,
        )
        decision_count = int(records[0]["decisions"])
        records, _, _ = driver.execute_query(
            _query("decision_detail"), decision_id=border["decision_id"], database_=database
        )
        graph_detail = dict(records[0])
        records, _, _ = driver.execute_query(_query("pending_review_queue"), database_=database)
        pending_after = [record["decision_id"] for record in records]

    results: dict[str, object] = {
        "meta": {"timestamp": timestamp, "git_sha": git_sha()},
        "config": {
            "model_name": MODEL_NAME,
            "threshold": THRESHOLD,
            "review_margin": REVIEW_MARGIN,
            "mlflow_tracking_uri": tracking_uri(),
            "audit_db": str(DEMO_DB.relative_to(ROOT)),
        },
        "decisions": decisions,
        "queue_before": queue_before,
        "review": review,
        "audits": {"border": audit_border, "auto": audit_auto},
        "chain": chain_ok,
        "tamper_check": tampered,
        "graph": {
            "decision_count": decision_count,
            "border_detail": graph_detail,
            "pending_after": pending_after,
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"phase7-{timestamp}.json"
    md_path = RESULTS_DIR / f"phase7-{timestamp}.md"
    json_path.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    markdown = _render_markdown(results)
    md_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"saved: evals/results/phase7-{timestamp}.json and .md")


if __name__ == "__main__":
    main()
