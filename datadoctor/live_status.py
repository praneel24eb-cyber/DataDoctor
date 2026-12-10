"""Live status of an LLM judging run, for the progress panel (calls done / planned, tokens, rate, ETA, answers so far).

The service layer fills this while ``run_llm_judge`` works; the API shows it on the job. It holds no ground truth.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

MAX_ANSWERS = 300  # newest answers kept in the live view; the finished run holds all of them


class LiveReporter:
    def __init__(self, emit: Callable[[Dict[str, Any]], None], *, provider: str, model_id: Optional[str], planned: int,
                 routed: int, row_info: Callable[[int], Dict[str, Any]]) -> None:
        self._emit = emit
        self._row_info = row_info
        self.provider, self.model_id = provider, model_id
        self.planned, self.routed = int(planned), int(routed)
        self.client: Any = None  # GuardedLiveClient (live providers): source of tokens, rate and ETA
        self.answers: List[Dict[str, Any]] = []
        self.answers_total = 0
        self.live_answers = 0
        self.cached_answers = 0
        self._t0 = time.monotonic()

    def answer(self, index: int, origin: str, label: str, confidence: float, rationale: str, answered_at: str) -> None:
        info = self._row_info(int(index))
        self.answers_total += 1
        self.live_answers += origin == "live"
        self.cached_answers += origin == "cached"
        self.answers.append({
            **info, "verdict": label or None, "confidence": round(float(confidence), 3), "rationale": rationale,
            "origin": origin, "answered_at": answered_at,
        })
        del self.answers[:-MAX_ANSWERS]
        self.push()

    def snapshot(self, *, finished: bool = False, stopped: Optional[str] = None, not_judged: int = 0) -> Dict[str, Any]:
        stats = getattr(self.client, "stats", None)
        elapsed = max(1e-6, time.monotonic() - self._t0)
        calls = int(stats.calls) if stats else self.live_answers
        return {
            "provider": self.provider, "model_id": self.model_id, "routed": self.routed, "planned_calls": self.planned,
            "calls_done": calls, "cached_answers": self.cached_answers, "answers_total": self.answers_total,
            "input_tokens": int(stats.input_tokens) if stats else 0, "output_tokens": int(stats.output_tokens) if stats else 0,
            "rate_limit_waits": int(stats.rate_limit_waits) if stats else 0,
            "calls_per_minute": round(calls / elapsed * 60.0, 2) if calls else 0.0,
            "eta_seconds": round(float(self.client.eta_seconds()), 1) if self.client is not None and not finished else 0.0,
            "stopped": stopped or (stats.stopped if stats else None), "not_judged": int(not_judged), "finished": bool(finished),
            "answers": list(self.answers),
        }

    def push(self, **kw: Any) -> None:
        self._emit(self.snapshot(**kw))
