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
            created_at: str | None = None) -> int:
        if decision not in {"confirm_original", "accept_suggestion", "custom_label", "dismiss", "skip"}:
            raise ValueError(f"Invalid review decision: {decision}")
        if decision == "confirm_original": final_label = int(original_label)
        elif decision == "accept_suggestion":
            if suggested_label is None: raise ValueError("accept_suggestion requires suggested_label")
            final_label = int(suggested_label)
        elif decision == "custom_label" and final_label is None:
            raise ValueError("custom_label requires final_label")
        elif decision in {"dismiss", "skip"}: final_label = None
        with self._connect() as db:
            cur = db.execute("""INSERT INTO review_decisions
              (dataset_fingerprint,sample_id,sample_sha1,original_label,suggested_label,suggestion_source,decision,final_label,reviewer,note,created_at)
              VALUES (?,?,?,?,?,?,?,?,?,?,?)""", (fingerprint, int(sample_id), sample_sha1, int(original_label), suggested_label,
               suggestion_source, decision, final_label, reviewer, note, created_at or datetime.now(timezone.utc).isoformat()))
            return int(cur.lastrowid)

    def decisions(self, fingerprint: str | None = None, *, latest_only: bool = False) -> list[dict[str, Any]]:
        where, args = ("WHERE dataset_fingerprint=?", (fingerprint,)) if fingerprint else ("", ())
        if latest_only:
            where = (where + " AND " if where else "WHERE ") + "decision_id IN (SELECT MAX(decision_id) FROM review_decisions GROUP BY dataset_fingerprint,sample_id)"
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(f"SELECT * FROM review_decisions {where} ORDER BY decision_id", args)]
