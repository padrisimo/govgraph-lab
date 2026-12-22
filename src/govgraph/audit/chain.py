"""Phase 7: append-only, hash-chained audit log stored in SQLite.

Each entry stores the SHA-256 hash of the previous entry and a hash of its own canonical
JSON, so changing a past entry breaks verification. The local SQLite file stands in for
the AWS design: every entry is a self-contained JSON document that can be written once
to S3 with Object Lock (compliance mode) and bucket versioning in Phase 9.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = ROOT / "data" / "audit" / "audit_log.db"
GENESIS_HASH = "0" * 64
KINDS = ("decision", "review")

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY,
    decision_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('decision', 'review')),
    recorded_at TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_log_decision ON audit_log(decision_id);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;
"""


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def entry_hash(entry: dict[str, object]) -> str:
    """SHA-256 over a canonical entry representation."""
    return hashlib.sha256(canonical_json(entry).encode("utf-8")).hexdigest()


def _row_to_entry(row: sqlite3.Row) -> dict[str, object]:
    return {
        "seq": int(row["seq"]),
        "decision_id": row["decision_id"],
        "kind": row["kind"],
        "recorded_at": row["recorded_at"],
        "prev_hash": row["prev_hash"],
        "entry_hash": row["entry_hash"],
        "payload": json.loads(row["payload"]),
    }


class AuditLog:
    """Append-only log: no UPDATE/DELETE in the API, plus SQLite triggers as a guard."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def append(
        self,
        decision_id: str,
        kind: str,
        payload: dict[str, object],
        recorded_at: str | None = None,
    ) -> dict[str, object]:
        if kind not in KINDS:
            raise ValueError(f"Unknown audit entry kind: {kind}")
        timestamp = recorded_at or datetime.now(UTC).isoformat()
        payload_json = canonical_json(payload)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            last = conn.execute(
                "SELECT seq, entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            seq = int(last["seq"]) + 1 if last else 1
            prev_hash = str(last["entry_hash"]) if last else GENESIS_HASH
            core = {
                "seq": seq,
                "decision_id": decision_id,
                "kind": kind,
                "recorded_at": timestamp,
                "prev_hash": prev_hash,
                "payload": payload_json,
            }
            digest = entry_hash(core)
            conn.execute(
                "INSERT INTO audit_log "
                "(seq, decision_id, kind, recorded_at, prev_hash, entry_hash, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    seq,
                    decision_id,
                    kind,
                    timestamp,
                    prev_hash,
                    digest,
                    payload_json,
                ),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return {
            "seq": seq,
            "decision_id": decision_id,
            "kind": kind,
            "recorded_at": timestamp,
            "prev_hash": prev_hash,
            "entry_hash": digest,
            "payload": payload,
        }

    def _rows(self, decision_id: str | None = None) -> list[sqlite3.Row]:
        conn = self._connect()
        try:
            if decision_id is None:
                return conn.execute("SELECT * FROM audit_log ORDER BY seq").fetchall()
            return conn.execute(
                "SELECT * FROM audit_log WHERE decision_id = ? ORDER BY seq",
                (decision_id,),
            ).fetchall()
        finally:
            conn.close()

    def entries_for(self, decision_id: str) -> list[dict[str, object]]:
        return [_row_to_entry(row) for row in self._rows(decision_id)]

    def entries(self) -> list[dict[str, object]]:
        return [_row_to_entry(row) for row in self._rows()]


def verify_chain(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, object]:
    """Recompute the chain from genesis; report any tampered or broken entry."""
    path = Path(db_path)
    if not path.exists():
        return {
            "ok": True,
            "entries": 0,
            "errors": [],
            "first_bad_seq": None,
            "head_hash": None,
        }
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        try:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY seq").fetchall()
        except sqlite3.OperationalError:
            rows = []
    finally:
        conn.close()

    errors: list[str] = []
    first_bad_seq: int | None = None
    prev_hash = GENESIS_HASH
    for expected_seq, row in enumerate(rows, start=1):
        seq = int(row["seq"])
        core = {
            "seq": row["seq"],
            "decision_id": row["decision_id"],
            "kind": row["kind"],
            "recorded_at": row["recorded_at"],
            "prev_hash": row["prev_hash"],
            "payload": row["payload"],
        }
        recomputed = entry_hash(core)
        problems: list[str] = []
        if seq != expected_seq:
            problems.append(f"expected seq {expected_seq}, got {seq}")
        if row["prev_hash"] != prev_hash:
            problems.append(f"prev_hash does not match entry {expected_seq - 1}")
        if row["entry_hash"] != recomputed:
            problems.append("entry_hash does not match entry content")
        try:
            json.loads(row["payload"])
        except json.JSONDecodeError:
            problems.append("payload is not valid JSON")
        if problems:
            if first_bad_seq is None:
                first_bad_seq = seq
            errors.extend(f"seq {seq}: {problem}" for problem in problems)
        prev_hash = row["entry_hash"]
    return {
        "ok": not errors,
        "entries": len(rows),
        "errors": errors,
        "first_bad_seq": first_bad_seq,
        "head_hash": prev_hash if rows else None,
    }


if __name__ == "__main__":
    import sys

    report = verify_chain(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DB_PATH)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)
