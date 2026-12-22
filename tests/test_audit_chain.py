"""Unit tests for the Phase 7 append-only hash-chained audit log."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from govgraph.audit.chain import GENESIS_HASH, AuditLog, verify_chain


def _log(tmp_path: Path) -> AuditLog:
    log = AuditLog(tmp_path / "audit.db")
    log.append(
        "d1",
        "decision",
        {"decision_id": "d1", "applicant_id": "A-0001", "score": 0.42, "outcome": "approved"},
        recorded_at="2026-12-22T10:00:00+00:00",
    )
    log.append(
        "d2",
        "decision",
        {"decision_id": "d2", "applicant_id": "A-0002", "score": 0.55, "outcome": "pending_review"},
        recorded_at="2026-12-22T10:00:01+00:00",
    )
    log.append(
        "d2",
        "review",
        {"decision_id": "d2", "reviewer": "alice", "action": "approve", "outcome": "declined"},
        recorded_at="2026-12-22T10:00:02+00:00",
    )
    return log


def test_append_links_hashes_and_verifies(tmp_path: Path) -> None:
    log = _log(tmp_path)
    entries = log.entries()
    assert [entry["seq"] for entry in entries] == [1, 2, 3]
    assert entries[0]["prev_hash"] == GENESIS_HASH
    assert entries[1]["prev_hash"] == entries[0]["entry_hash"]
    assert entries[2]["prev_hash"] == entries[1]["entry_hash"]
    assert entries[0]["entry_hash"] != entries[1]["entry_hash"]

    report = verify_chain(log.db_path)
    assert report["ok"] is True
    assert report["entries"] == 3
    assert report["errors"] == []
    assert report["head_hash"] == entries[-1]["entry_hash"]
    assert [entry["kind"] for entry in log.entries_for("d2")] == ["decision", "review"]


def test_append_only_triggers_block_update_and_delete(tmp_path: Path) -> None:
    log = _log(tmp_path)
    conn = sqlite3.connect(log.db_path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE audit_log SET payload = '{}' WHERE seq = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM audit_log WHERE seq = 1")
        conn.rollback()
    finally:
        conn.close()
    assert verify_chain(log.db_path)["ok"] is True


def test_verify_chain_detects_one_byte_tamper_in_past_entry(tmp_path: Path) -> None:
    log = _log(tmp_path)
    conn = sqlite3.connect(log.db_path)
    try:
        payload = conn.execute("SELECT payload FROM audit_log WHERE seq = 1").fetchone()[0]
        assert "A-0001" in payload
        tampered = payload.replace("A-0001", "A-0002", 1)  # one changed byte
        # A privileged attacker with DB write access can drop the trigger and edit a row.
        conn.execute("DROP TRIGGER audit_log_no_update")
        conn.execute("UPDATE audit_log SET payload = ? WHERE seq = 1", (tampered,))
        conn.commit()
    finally:
        conn.close()

    report = verify_chain(log.db_path)
    assert report["ok"] is False
    assert report["entries"] == 3
    assert report["first_bad_seq"] == 1
    assert any("entry_hash" in error for error in report["errors"])
    # The stored hash no longer matches the edited payload; the next entry's link still
    # points at that stored hash (rewriting the hash too is caught by the linked test).
    assert not any("seq 2" in error for error in report["errors"])


def test_verify_chain_detects_tampered_hash_and_sequence_hole(tmp_path: Path) -> None:
    log = _log(tmp_path)
    conn = sqlite3.connect(log.db_path)
    try:
        conn.execute("DROP TRIGGER audit_log_no_update")
        old_hash = conn.execute("SELECT entry_hash FROM audit_log WHERE seq = 2").fetchone()[0]
        bad_hash = ("0" if old_hash[0] != "0" else "1") + old_hash[1:]
        conn.execute("UPDATE audit_log SET entry_hash = ? WHERE seq = 2", (bad_hash,))
        conn.commit()
    finally:
        conn.close()
    report = verify_chain(log.db_path)
    assert report["ok"] is False
    assert report["first_bad_seq"] == 2
    assert any("entry_hash" in error for error in report["errors"])
    assert any("seq 3: prev_hash" in error for error in report["errors"])


def test_verify_chain_missing_file_is_ok(tmp_path: Path) -> None:
    report = verify_chain(tmp_path / "missing.db")
    assert report == {
        "ok": True,
        "entries": 0,
        "errors": [],
        "first_bad_seq": None,
        "head_hash": None,
    }
    assert json.dumps(report)
