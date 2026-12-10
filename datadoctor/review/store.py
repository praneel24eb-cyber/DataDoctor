from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def dataset_fingerprint(sample_hashes: list[str], class_names: list[str]) -> str:
    payload = json.dumps({"hashes": sorted(map(str, sample_hashes)), "classes": list(class_names)}, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


DUPLICATE_WINDOW_S = 2.0


class ReviewStore:
    """Append-only SQLite review history; decisions are never overwritten."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS review_decisions (
              decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
              dataset_fingerprint TEXT NOT NULL, sample_id INTEGER NOT NULL,
              sample_sha1 TEXT NOT NULL, original_label INTEGER NOT NULL,
              suggested_label INTEGER, suggestion_source TEXT,
              decision TEXT NOT NULL CHECK(decision IN ('confirm_original','accept_suggestion','custom_label','dismiss','skip')),
              final_label INTEGER, reviewer TEXT, note TEXT, created_at TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS review_latest ON review_decisions(dataset_fingerprint, sample_id, decision_id)")

    @contextmanager
    def _connect(self):
        # sqlite3's own context manager commits but never closes; an open handle
        # keeps the file locked on Windows (run directories cannot be moved).
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, *, fingerprint: str, sample_id: int, sample_sha1: str, original_label: int,
            decision: str, suggested_label: int | None = None, suggestion_source: str | None = None,
            final_label: int | None = None, reviewer: str | None = None, note: str | None = None,
            created_at: str | None = None, request_id: str | None = None) -> int:
        """Append a decision and return its id.

        Idempotent: a repeat of the same ``request_id`` (a client retry or double submit) returns the original
        decision id instead of logging a second entry. Without a request id, an identical decision for the same
        sample within ``DUPLICATE_WINDOW_S`` seconds is treated as the same click.
        """
        if decision not in {"confirm_original", "accept_suggestion", "custom_label", "dismiss", "skip"}:
            raise ValueError(f"Invalid review decision: {decision}")
        if decision == "confirm_original": final_label = int(original_label)
        elif decision == "accept_suggestion":
            if suggested_label is None: raise ValueError("accept_suggestion requires suggested_label")
            final_label = int(suggested_label)
        elif decision == "custom_label" and final_label is None:
            raise ValueError("custom_label requires final_label")
        elif decision in {"dismiss", "skip"}: final_label = None
        now = created_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            self._ensure_request_id(db)
            if request_id:
                row = db.execute("SELECT decision_id FROM review_decisions WHERE dataset_fingerprint=? AND request_id=?",
                                 (fingerprint, request_id)).fetchone()
                if row:
                    return int(row[0])
            elif created_at is None:
                last = db.execute("""SELECT decision_id, decision, final_label, note, reviewer, created_at FROM review_decisions
                                     WHERE dataset_fingerprint=? AND sample_id=? ORDER BY decision_id DESC LIMIT 1""",
                                  (fingerprint, int(sample_id))).fetchone()
                if last and (last[1], last[2], last[3], last[4]) == (decision, final_label, note, reviewer):
                    try:
                        age = (datetime.fromisoformat(now) - datetime.fromisoformat(last[5])).total_seconds()
                    except ValueError:
                        age = DUPLICATE_WINDOW_S + 1
                    if 0 <= age <= DUPLICATE_WINDOW_S:
                        return int(last[0])
            try:
                cur = db.execute("""INSERT INTO review_decisions
                  (dataset_fingerprint,sample_id,sample_sha1,original_label,suggested_label,suggestion_source,decision,final_label,reviewer,note,created_at,request_id)
                  VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", (fingerprint, int(sample_id), sample_sha1, int(original_label), suggested_label,
                   suggestion_source, decision, final_label, reviewer, note, now, request_id or None))
            except sqlite3.IntegrityError:  # two identical requests raced: the other one won
                row = db.execute("SELECT decision_id FROM review_decisions WHERE dataset_fingerprint=? AND request_id=?",
                                 (fingerprint, request_id)).fetchone()
                if row:
                    return int(row[0])
                raise
            return int(cur.lastrowid)

    @staticmethod
    def _ensure_request_id(db) -> None:
        """Add the request_id column to a store created before idempotent decisions (only when writing)."""
        cols = {r[1] for r in db.execute("PRAGMA table_info(review_decisions)")}
        if "request_id" not in cols:
            db.execute("ALTER TABLE review_decisions ADD COLUMN request_id TEXT")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS review_request ON review_decisions(dataset_fingerprint, request_id) WHERE request_id IS NOT NULL")

    def decisions(self, fingerprint: str | None = None, *, latest_only: bool = False) -> list[dict[str, Any]]:
        where, args = ("WHERE dataset_fingerprint=?", (fingerprint,)) if fingerprint else ("", ())
        if latest_only:
            where = (where + " AND " if where else "WHERE ") + "decision_id IN (SELECT MAX(decision_id) FROM review_decisions GROUP BY dataset_fingerprint,sample_id)"
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(f"SELECT * FROM review_decisions {where} ORDER BY decision_id", args)]
