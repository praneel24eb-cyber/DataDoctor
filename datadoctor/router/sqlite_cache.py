"""SQLite response cache and token ledger for Phase 4 LLM calls."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, Optional, Union


class LLMCacheDB:
    """Cache responses by sample, clean-medoid context, model, and prompt mode.

    The context hash intentionally does not include a random seed.  Static clean
    medoids therefore let equivalent samples reuse a response across benchmark
    seeds without allowing a response generated for an anchored prompt to leak
    into a blind prompt.
    """

    def __init__(self, db_path: Union[str, Path] = ".cache/datadoctor/llm_cache.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    sample_sha1 TEXT NOT NULL,
                    medoids_hash TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_mode TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    raw_response TEXT NOT NULL,
                    suggested_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    rationale TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (sample_sha1, medoids_hash, model_id, prompt_mode)
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def get(
        self, sample_sha1: str, medoids_hash: str, model_id: str, prompt_mode: str = "blind"
    ) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT suggested_label, confidence, rationale, input_tokens,
                       output_tokens, raw_response
                FROM llm_cache
                WHERE sample_sha1 = ? AND medoids_hash = ? AND model_id = ? AND prompt_mode = ?
                """,
                (sample_sha1, medoids_hash, model_id, prompt_mode),
            ).fetchone()
        finally:
            conn.close()
        return None if row is None else dict(row)

    def put(
        self,
        sample_sha1: str,
        medoids_hash: str,
        model_id: str,
        prompt_mode: str,
        prompt_text: str,
        raw_response: str,
        suggested_label: str,
        confidence: float,
        rationale: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    sample_sha1, medoids_hash, model_id, prompt_mode, prompt_text,
                    raw_response, suggested_label, confidence, rationale,
                    input_tokens, output_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample_sha1,
                    medoids_hash,
                    model_id,
                    prompt_mode,
                    prompt_text,
                    raw_response,
                    suggested_label,
                    float(confidence),
                    rationale,
                    int(input_tokens),
                    int(output_tokens),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_token_summary(self) -> Dict[str, int]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COUNT(*) FROM llm_cache"
            ).fetchone()
        finally:
            conn.close()
        return {
            "total_input_tokens": int(row[0]),
            "total_output_tokens": int(row[1]),
            "total_queries": int(row[2]),
        }


__all__ = ["LLMCacheDB"]
