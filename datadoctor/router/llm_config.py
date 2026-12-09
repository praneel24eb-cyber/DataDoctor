"""Configuration, rate limiting, retry, and cost accounting for LLM Judge."""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, Dict, Optional, TypeVar, Union

import yaml

T = TypeVar("T")

_DEFAULT_LLM_CONFIG: Dict[str, Any] = {
    "default_provider": "groq",
    "budget_cap_fraction": 0.02,
    "min_confidence_to_relabel": 0.60,
    "providers": {
        "groq": {
            "model_id": "llama-3.3-70b-versatile",
            "temperature": 0.0,
            "max_rpm": 28,
            "virtual_cost_per_1m_input_tokens": 0.59,
            "virtual_cost_per_1m_output_tokens": 0.79,
        },
        "gemini": {
            "model_id": "gemini-2.5-flash",
            "temperature": 0.0,
            "max_rpm": 14,
            "virtual_cost_per_1m_input_tokens": 0.15,
            "virtual_cost_per_1m_output_tokens": 0.60,
        },
        "mock": {
            "model_id": "deterministic-mock-v1",
            "temperature": 0.0,
            "max_rpm": 100000,
            "virtual_cost_per_1m_input_tokens": 0.0,
            "virtual_cost_per_1m_output_tokens": 0.0,
        },
    },
}


def load_llm_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load LLM configuration from ``configs/llm.yaml`` (with safe fallback)."""
    resolved = Path(path) if path is not None else Path(__file__).resolve().parents[2] / "configs" / "llm.yaml"
    if not resolved.exists():
        return dict(_DEFAULT_LLM_CONFIG)
    with resolved.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    merged = dict(_DEFAULT_LLM_CONFIG)
    merged.update({k: v for k, v in data.items() if k != "providers"})
    providers = dict(_DEFAULT_LLM_CONFIG["providers"])
    for name, cfg in (data.get("providers") or {}).items():
        providers[name] = {**providers.get(name, {}), **cfg}
    merged["providers"] = providers
    return merged


def compute_prompt_hash(
    template_text: str,
    temperature: float = 0.0,
    parser_version: str = "v1",
) -> str:
    """Compute a stable SHA-1 digest over prompt template, temperature, and parser version."""
    payload = f"{parser_version}|{float(temperature):.4f}|{template_text}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def compute_virtual_cost_usd(
    input_tokens: int,
    output_tokens: int,
    provider_cfg: Dict[str, Any],
) -> float:
    """Compute virtual USD cost from per-1M token pricing."""
    in_price = float(provider_cfg.get("virtual_cost_per_1m_input_tokens", 0.0))
    out_price = float(provider_cfg.get("virtual_cost_per_1m_output_tokens", 0.0))
    return (int(input_tokens) / 1_000_000.0) * in_price + (int(output_tokens) / 1_000_000.0) * out_price


class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter driven by ``max_rpm`` with injectable clock."""

    def __init__(
        self,
        max_rpm: float,
        *,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_rpm = float(max_rpm)
        self._rate_per_sec = self.max_rpm / 60.0 if self.max_rpm > 0 else float("inf")
        self._capacity = 1.0
        self._tokens = 1.0
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._last_refill = float(time_fn())
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Acquire one request token, sleeping if needed. Returns wait duration in seconds."""
        if not self._rate_per_sec or self._rate_per_sec == float("inf"):
            return 0.0
        with self._lock:
            now = float(self._time_fn())
            elapsed = max(0.0, now - self._last_refill)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate_per_sec)
            self._last_refill = now

            waited = 0.0
            if self._tokens < 1.0:
                deficit = 1.0 - self._tokens
                waited = deficit / self._rate_per_sec
                self._sleep_fn(waited)
                now_after = float(self._time_fn())
                elapsed_after = max(0.0, now_after - self._last_refill)
                self._tokens = min(self._capacity, self._tokens + elapsed_after * self._rate_per_sec)
                self._last_refill = now_after

            self._tokens = max(0.0, self._tokens - 1.0)
            return waited


def _is_retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "rate limit", "too many requests", "500", "502", "503", "504", "timeout"))


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 5,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: Optional[random.Random] = None,
) -> T:
    """Execute ``fn()`` with exponential backoff and jitter on 429/5xx errors (max 5 attempts)."""
    rand = rng or random.Random(42)
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, int(max_attempts))):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts or not _is_retryable_error(exc):
                raise
            delay = float(base_delay) * (2 ** attempt) + rand.uniform(0.0, 0.25 * float(base_delay))
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


__all__ = [
    "TokenBucketRateLimiter",
    "call_with_retry",
    "compute_prompt_hash",
    "compute_virtual_cost_usd",
    "load_llm_config",
]
