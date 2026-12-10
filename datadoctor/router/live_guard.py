"""A guarded live LLM client for the product (service layer): free-plan limits, 429 handling, clean stop.

The research runner is untouched: ``run_llm_judge`` only uses this when the service passes it in.

What it does for a live provider (Groq's free plan by default):

* throttles by requests per minute AND tokens per minute (a sliding 60 s window, kept below a safety margin);
* on a 429 it honours ``retry-after`` (or the "try again in ..." text) and retries;
* on a per-day 429 it raises :class:`LiveJudgeStopped` so the judge stops cleanly: answers already received stay in the
  sqlite cache and the rest are marked "not judged";
* asks gpt-oss models for ``reasoning_effort="low"`` and caps the output tokens;
* logs input/output tokens per call and reports progress (calls done / planned, tokens, ETA).

A 429 never costs money; the free plan simply refuses the call.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional, Tuple

logger = logging.getLogger("datadoctor.live_llm")

# Free-plan limits of Groq's openai/gpt-oss-120b (requests/min, requests/day, tokens/min, tokens/day).
# The model id itself stays configurable in configs/llm.yaml; override these with a ``limits`` block there if a plan changes.
DEFAULT_LIMITS: Dict[str, Dict[str, float]] = {
    "groq": {"rpm": 30, "rpd": 1000, "tpm": 8000, "tpd": 200000},
}
TPM_SAFETY = 7000          # stay under this many tokens in any 60 s window (the limit is 8000)
RPM_SAFETY = 28            # stay under this many requests per minute (the limit is 30)
MAX_OUTPUT_TOKENS = 400    # a JSON verdict is ~60 tokens; this leaves room for brief low-effort reasoning
REASONING_EFFORT = "low"
MAX_RATE_WAITS = 6         # per-minute 429s waited out per call before giving up on the call
MAX_WAIT_S = 90.0
DEFAULT_WAIT_S = 20.0
CHARS_PER_TOKEN = 4.0

# Patchable in tests so no test ever sleeps for real.
_sleep: Callable[[float], None] = time.sleep
_now: Callable[[], float] = time.monotonic


class LiveJudgeStopped(Exception):
    """The live judge must stop (daily quota used up, or the provider keeps refusing). Not an error: the run goes on."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason  # "daily_limit" | "provider_unavailable"


NOT_JUDGED_TEXT = {
    "daily_limit": "Not judged (daily limit reached)",
    "provider_unavailable": "Not judged (the provider kept refusing calls)",
}


def estimate_call_tokens(n_classes: int, avg_text_chars: float, *, max_output: int = MAX_OUTPUT_TOKENS) -> Tuple[int, int]:
    """Rough (input, output) tokens of one judge call: instructions, class list, reference examples, the target text."""
    per_text = min(500.0, max(10.0, avg_text_chars)) / CHARS_PER_TOKEN
    ref_classes = min(int(n_classes), 20)
    input_tokens = 150 + 6 * int(n_classes) + per_text + ref_classes * (per_text + 12)
    output_tokens = min(int(max_output), 160)
    return int(math.ceil(input_tokens)), int(output_tokens)


def estimate_prompt_tokens(prompt: str) -> int:
    return int(math.ceil(len(prompt) / CHARS_PER_TOKEN)) + 8


def live_plan_numbers(provider: str, planned_calls: int, n_classes: int, avg_text_chars: float,
                      limits: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Estimated tokens and time for ``planned_calls`` live calls against the provider's daily limits."""
    lim = dict(DEFAULT_LIMITS.get(provider, {}), **(limits or {}))
    in_tok, out_tok = estimate_call_tokens(n_classes, avg_text_chars)
    total = planned_calls * (in_tok + out_tok)
    tpd, rpd = lim.get("tpd"), lim.get("rpd")
    calls_per_day = planned_calls
    if tpd:
        calls_per_day = min(calls_per_day, int(tpd // max(1, in_tok + out_tok)))
    if rpd:
        calls_per_day = min(calls_per_day, int(rpd))
    calls_per_day = max(1, calls_per_day)
    days = int(math.ceil(planned_calls / calls_per_day)) if planned_calls else 0
    tpm = min(lim.get("tpm", 10**9), TPM_SAFETY)
    rpm = min(lim.get("rpm", 10**9), RPM_SAFETY)
    per_minute = max(0.1, min(rpm, tpm / max(1, in_tok + out_tok)))
    minutes = planned_calls / per_minute if planned_calls else 0.0
    fits = days <= 1
    warn = None
    if not fits:
        warn = (
            f"This run will not fit in one day on the free plan: about {total:,} tokens against {int(tpd or 0):,} tokens per day "
            f"(roughly {calls_per_day} calls a day). It will judge what fits, mark the rest 'not judged (daily limit reached)', "
            f"and a re-run tomorrow continues from the saved answers (about {days} days in all)."
        )
    return {
        "est_input_tokens_per_call": in_tok, "est_output_tokens_per_call": out_tok, "est_total_tokens": int(total),
        "tokens_per_day": int(tpd) if tpd else None, "requests_per_day": int(rpd) if rpd else None,
        "fits_in_one_day": bool(fits), "days_needed": days, "est_minutes": round(minutes, 1), "est_seconds": minutes * 60.0,
        "warning": warn,
    }


def _status(exc: BaseException) -> Optional[int]:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _retry_after(exc: BaseException) -> Optional[float]:
    """Seconds to wait, from the retry-after header or the provider's "try again in 1m7.2s" text."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or getattr(exc, "headers", None) or {}
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        value = None
    if value is not None:
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    match = re.search(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?", str(exc), re.I)
    if match and any(match.groups()):
        h, m, s = (float(g) if g else 0.0 for g in match.groups())
        return h * 3600 + m * 60 + s
    return None


def classify_rate_limit(exc: BaseException) -> Optional[str]:
    """``"daily"`` or ``"minute"`` for a 429, else None."""
    text = str(exc).lower()
    if _status(exc) != 429 and "429" not in text and "rate limit" not in text and "too many requests" not in text:
        return None
    if re.search(r"per day|\(tpd\)|\(rpd\)|daily", text):
        return "daily"
    wait = _retry_after(exc)
    if wait is not None and wait > 300:
        return "daily"
    return "minute"


@dataclass
class LiveStats:
    planned: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    waited_s: float = 0.0
    rate_limit_waits: int = 0
    stopped: Optional[str] = None
    log: list = field(default_factory=list)  # (input_tokens, output_tokens) per call

    def summary(self) -> Dict[str, Any]:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "rate_limit_waits": self.rate_limit_waits, "waited_s": round(self.waited_s, 1), "stopped": self.stopped}


ProgressFn = Callable[[float, str], None]


class GuardedLiveClient:
    """``complete(prompt, model_id=...)`` for ``run_llm_judge(client=...)``, with the guards described above."""

    def __init__(
        self,
        provider: str,
        completion: Callable[..., Tuple[str, int, int]],
        *,
        limits: Optional[Dict[str, float]] = None,
        planned_calls: int = 0,
        progress: Optional[ProgressFn] = None,
        temperature: float = 0.0,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> None:
        self.provider = provider
        self._completion = completion
        lim = dict(DEFAULT_LIMITS.get(provider, {}), **(limits or {}))
        self.tpm = min(float(lim.get("tpm", 10**9)), TPM_SAFETY)
        self.rpm = min(float(lim.get("rpm", 10**9)), RPM_SAFETY)
        self.tpd = float(lim["tpd"]) if lim.get("tpd") else None
        self.rpd = float(lim["rpd"]) if lim.get("rpd") else None
        self.temperature = temperature
        self.max_output_tokens = int(max_output_tokens)
        self.stats = LiveStats(planned=int(planned_calls))
        self._progress = progress
        self._window: Deque[Tuple[float, int]] = deque()  # (time, tokens) of calls in the last 60 s
        self._no_reasoning_param = False

    # -- throttling ---------------------------------------------------------------------------------------------
    def _drop_old(self, now: float) -> None:
        while self._window and now - self._window[0][0] >= 60.0:
            self._window.popleft()

    def _throttle(self, est_tokens: int) -> None:
        while True:
            now = _now()
            self._drop_old(now)
            used = sum(t for _, t in self._window)
            fits_tokens = used + est_tokens <= self.tpm or not self._window
            fits_requests = len(self._window) < self.rpm
            if fits_tokens and fits_requests:
                return
            wait = max(0.05, 60.0 - (now - self._window[0][0]) + 0.05)
            self._wait(wait)

    def _wait(self, seconds: float) -> None:
        seconds = max(0.0, float(seconds))
        self.stats.waited_s += seconds
        _sleep(seconds)

    # -- one call -----------------------------------------------------------------------------------------------
    def _call(self, model_id: str, prompt: str) -> Tuple[str, int, int]:
        kwargs: Dict[str, Any] = {"temperature": self.temperature, "max_tokens": self.max_output_tokens}
        if "gpt-oss" in model_id and not self._no_reasoning_param:
            kwargs["reasoning_effort"] = REASONING_EFFORT
        try:
            return self._completion(self.provider, model_id, prompt, **kwargs)
        except TypeError:
            raise
        except Exception as exc:
            if _status(exc) == 400 and "reasoning" in str(exc).lower() and "reasoning_effort" in kwargs:
                self._no_reasoning_param = True  # this model/SDK does not take it: ask again without
                kwargs.pop("reasoning_effort")
                return self._completion(self.provider, model_id, prompt, **kwargs)
            raise

    def complete(self, prompt: str, *, model_id: str) -> Tuple[str, int, int]:
        est = estimate_prompt_tokens(prompt) + min(self.max_output_tokens, 160)
        if self.rpd is not None and self.stats.calls >= self.rpd:
            raise self._stop("daily_limit", "The daily request limit of the free plan was reached.")
        if self.tpd is not None and self.stats.input_tokens + self.stats.output_tokens + est > self.tpd:
            raise self._stop("daily_limit", "The daily token limit of the free plan would be exceeded.")
        waits = 0
        while True:
            self._throttle(est)
            try:
                raw, in_tok, out_tok = self._call(model_id, prompt)
                break
            except Exception as exc:
                kind = classify_rate_limit(exc)
                if kind == "daily":
                    raise self._stop("daily_limit", "The provider reported that the daily limit was reached.") from exc
                if kind == "minute":
                    waits += 1
                    self.stats.rate_limit_waits += 1
                    if waits > MAX_RATE_WAITS:
                        raise self._stop("provider_unavailable",
                                         f"The provider still refused the call after {MAX_RATE_WAITS} waits.") from exc
                    delay = min(MAX_WAIT_S, (_retry_after(exc) or DEFAULT_WAIT_S) + 0.5)
                    logger.info("live llm: per-minute limit, waiting %.1fs (wait %d/%d)", delay, waits, MAX_RATE_WAITS)
                    self._wait(delay)
                    continue
                raise
        in_tok, out_tok = int(in_tok or 0), int(out_tok or 0)
        used = in_tok + out_tok if (in_tok or out_tok) else est
        self._window.append((_now(), used))
        self.stats.calls += 1
        self.stats.input_tokens += in_tok
        self.stats.output_tokens += out_tok
        self.stats.log.append((in_tok, out_tok))
        logger.info("live llm call %d: %d input + %d output tokens", self.stats.calls, in_tok, out_tok)
        self._report()
        return raw, in_tok, out_tok

    # -- progress -----------------------------------------------------------------------------------------------
    def eta_seconds(self) -> float:
        remaining = max(0, self.stats.planned - self.stats.calls)
        if not remaining:
            return 0.0
        per_call = (self.stats.input_tokens + self.stats.output_tokens) / max(1, self.stats.calls) or 800
        per_minute = max(0.1, min(self.rpm, self.tpm / max(1.0, per_call)))
        return remaining / per_minute * 60.0

    def _report(self) -> None:
        if self._progress is None:
            return
        s = self.stats
        total = max(1, s.planned)
        eta = self.eta_seconds()
        left = "done" if eta <= 0 else (f"about {max(1, round(eta / 60))} min left" if eta >= 60 else f"about {round(eta)} s left")
        self._progress(
            min(1.0, s.calls / total),
            f"Live LLM judge: {s.calls} of {s.planned} calls, {s.input_tokens + s.output_tokens:,} tokens used, {left}",
        )

    def _stop(self, reason: str, message: str) -> LiveJudgeStopped:
        self.stats.stopped = reason
        logger.warning("live llm stopped (%s): %s", reason, message)
        return LiveJudgeStopped(reason, message)
