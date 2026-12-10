"""Live Groq judging on the FREE plan, with a fake provider: no network, no real sleeping.

Per-minute 429s are waited out (retry-after honoured), a per-day 429 stops the judge cleanly, answers already received
stay cached and a re-run continues from them, and tokens are throttled below the per-minute limit."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from datadoctor import service
from datadoctor.router import live_guard, llm_judge
from datadoctor.service import AuditSettings

WORDS = ("market", "stocks", "goal", "team", "court", "vote", "orbit", "rocket", "season", "profit")


class FakeHeaders(dict):
    pass


class FakeResponse:
    def __init__(self, headers):
        self.headers = FakeHeaders(headers)
        self.status_code = 429


class RateLimited(Exception):
    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.status_code = 429
        self.response = FakeResponse({"retry-after": str(retry_after)} if retry_after is not None else {})


MINUTE_429 = "Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): Limit 8000. Please try again in 7s."
DAY_429 = "Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000, Used 199900. Please try again in 6m43s."


class Provider:
    """The fake Groq: scripted failures, a call log, and a fake clock the guard sleeps on."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []
        self.requests = []   # kwargs of every attempt that reached the provider
        self.successes = 0
        self.minute_failures = 0   # fail this many attempts with a per-minute 429 first
        self.daily_after = None    # after this many successful calls every attempt is a per-day 429
        self.out_tokens = 60
        self.stamps = []           # (time, tokens) of successful calls

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def completion(self, provider, model_id, prompt, temperature=0.0, **kwargs):
        self.requests.append(dict(kwargs, prompt=prompt))
        if self.daily_after is not None and self.successes >= self.daily_after:
            raise RateLimited(DAY_429)
        if self.minute_failures:
            self.minute_failures -= 1
            raise RateLimited(MINUTE_429, retry_after=7)
        self.successes += 1
        in_tok = live_guard.estimate_prompt_tokens(prompt)
        self.stamps.append((self.now, in_tok + self.out_tokens))
        return json.dumps({"label": "y", "confidence": 0.9, "rationale": "Fake live judgement."}), in_tok, self.out_tokens


@pytest.fixture
def provider(monkeypatch):
    fake = Provider()
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(service, "_sdk_installed", lambda module: True)
    monkeypatch.setattr(llm_judge, "_live_completion", fake.completion)
    monkeypatch.setattr(live_guard, "_sleep", fake.sleep)
    monkeypatch.setattr(live_guard, "_now", lambda: fake.now)
    return fake


@pytest.fixture
def dirs(tmp_path):
    return {"runs_dir": tmp_path / "runs", "cache_dir": tmp_path / "cache", "llm_cache_path": tmp_path / "llm.db"}


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(1)
    n = 150
    path = tmp_path / "news.csv"
    pd.DataFrame({
        "text": [" ".join(rng.choice(WORDS, 10)) + f" story {i}" for i in range(n)],
        "label": [("x", "y", "z")[i % 3] for i in range(n)],
    }).to_csv(path, index=False)
    return path


def _settings():
    return AuditSettings(llm_provider="groq", budget_cap_fraction=0.2)


def _live_audit(dataset, dirs, **kw):
    return service.run_audit(dataset, None, _settings(), confirm_live=True, max_llm_calls=kw.pop("max_llm_calls", 500), **dirs, **kw)


def _cache_rows(path):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT COUNT(*) FROM llm_cache_v2").fetchone()[0]


def _planned(dataset, dirs, fake_extractor):
    mock = service.run_audit(dataset, None, AuditSettings(llm_provider="mock", budget_cap_fraction=0.2), **dirs)
    return len(mock.run["llm_routing"]["keys"])


def test_per_minute_429_is_waited_out_using_retry_after_and_the_run_completes(dataset, dirs, fake_extractor, provider):
    provider.minute_failures = 2
    result = _live_audit(dataset, dirs)
    judge = result.run["llm_judge"]
    assert judge["live"]["rate_limit_waits"] == 2 and judge["usage"]["calls"] == provider.successes > 0
    assert [round(s) for s in provider.sleeps if s >= 7][:2] == [8, 8]  # retry-after 7 s (+0.5 s margin), twice
    assert "not_judged" not in judge and result.run["bucket_counts"].get("llm_judge", 0) >= 1
    assert _cache_rows(dirs["llm_cache_path"]) == provider.successes


def test_daily_429_stops_cleanly_keeps_cached_answers_and_a_rerun_continues(dataset, dirs, fake_extractor, provider):
    provider.daily_after = 3
    first = _live_audit(dataset, dirs)  # must not raise
    judge = first.run["llm_judge"]
    assert judge["stopped_reason"] == "daily_limit" and judge["not_judged"] > 0
    planned = judge["not_judged"] + 3
    assert provider.successes == 3 and len(provider.requests) == 4  # one refused attempt, then it stopped asking
    assert _cache_rows(dirs["llm_cache_path"]) == 3
    assert any("not judged" in w and "daily limit" in w for w in first.run["warnings"])
    scores = pd.read_parquet(first.run_dir / "scores.parquet")
    unjudged = scores[scores["llm_rationale"] == "Not judged (daily limit reached)"]
    assert len(unjudged) == judge["not_judged"] and (unjudged["llm_source"] == "none").all()
    assert (scores["llm_source"] == "live").sum() == 3

    sid = int(scores.loc[scores["route_bucket"] != "test_split", "sample_id"].iloc[0])
    service.record_decision(first.run_dir, sid, "skip", reviewer="me")

    provider.daily_after = None  # tomorrow: the quota is back
    before = provider.successes
    second = _live_audit(dataset, dirs)
    assert second.run_id == first.run_id and not second.reused
    assert provider.successes - before == planned - 3  # only the missing calls: the 3 saved answers were reused
    assert "not_judged" not in second.run["llm_judge"] and "stopped_reason" not in second.run["llm_judge"]
    assert _cache_rows(dirs["llm_cache_path"]) == planned
    assert len(service.list_decisions(second.run_dir)) == 1  # the reviewer's decision survived the rebuild
    third = _live_audit(dataset, dirs)
    assert third.reused  # nothing left to judge: now it is a normal complete run


def test_tokens_per_minute_are_throttled_below_the_limit(dataset, dirs, fake_extractor, provider):
    provider.out_tokens = 700  # reasoning-heavy answers: 8 calls fill a minute's budget
    _live_audit(dataset, dirs)
    stamps = provider.stamps
    assert len(stamps) >= 5 and provider.sleeps, "the guard should have had to wait"
    worst = max(sum(t for (s, t) in stamps if start <= s < start + 60) for start, _ in stamps)
    assert worst <= 7000 + 600 < 8000  # under Groq's 8000 per minute (one call may overshoot its estimate)
    per_minute = max(sum(1 for (s, _) in stamps if start <= s < start + 60) for start, _ in stamps)
    assert per_minute <= live_guard.RPM_SAFETY


def test_requests_ask_for_low_reasoning_and_a_capped_output(dataset, dirs, fake_extractor, provider):
    _live_audit(dataset, dirs)
    assert provider.requests and all(r["reasoning_effort"] == "low" and r["max_tokens"] == live_guard.MAX_OUTPUT_TOKENS for r in provider.requests)
    assert all(len(r["prompt"]) < 6000 for r in provider.requests)  # a compact prompt


def test_a_model_that_rejects_reasoning_effort_is_asked_again_without_it(dataset, dirs, fake_extractor, provider, monkeypatch):
    class BadRequest(Exception):
        status_code = 400

    original = provider.completion

    def picky(p, m, prompt, temperature=0.0, **kwargs):
        if "reasoning_effort" in kwargs:
            provider.requests.append(dict(kwargs, prompt=prompt))
            raise BadRequest("Unsupported parameter: reasoning_effort (reasoning is not available)")
        return original(p, m, prompt, temperature, **kwargs)

    monkeypatch.setattr(llm_judge, "_live_completion", picky)
    result = _live_audit(dataset, dirs)
    assert result.run["llm_judge"]["usage"]["calls"] == provider.successes > 0


def test_progress_reports_calls_tokens_and_eta(dataset, dirs, fake_extractor, provider):
    messages = []
    _live_audit(dataset, dirs, progress_cb=lambda stage, fraction, message: messages.append(message) if stage == "llm" else None)
    live = [m for m in messages if m.startswith("Live LLM judge:")]
    assert live and "calls" in live[-1] and "tokens used" in live[-1]
    assert live[0].split(" of ")[1].split(" ")[0].isdigit()
    assert "min left" in live[0] or "s left" in live[0] or "done" in live[0]


def test_log_has_input_and_output_tokens_per_call(dataset, dirs, fake_extractor, provider, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="datadoctor.live_llm"):
        _live_audit(dataset, dirs)
    lines = [r.getMessage() for r in caplog.records if "live llm call" in r.getMessage()]
    assert len(lines) == provider.successes and all("input" in line and "output tokens" in line for line in lines)


def test_plan_shows_estimated_tokens_against_the_daily_limit_and_warns_when_it_will_not_fit(dataset, dirs, fake_extractor, provider):
    mock = service.run_audit(dataset, None, AuditSettings(llm_provider="mock", budget_cap_fraction=0.2), **dirs)
    plan = service.plan_live_llm(mock.run_dir, "groq", llm_cache_path=dirs["llm_cache_path"])
    assert plan.est_total_tokens and plan.tokens_per_day == 200000 and plan.fits_in_one_day is True and plan.day_warning is None
    assert "Free on Groq's free plan" in plan.message
    big = live_guard.live_plan_numbers("groq", 2000, 5, 300.0)
    assert big["fits_in_one_day"] is False and big["days_needed"] >= 2
    assert "will not fit in one day" in big["warning"] and "tomorrow continues from the saved answers" in big["warning"]


def test_free_plan_numbers_use_all_four_limits():
    small = live_guard.live_plan_numbers("groq", 100, 4, 200.0)
    assert small["fits_in_one_day"] and small["requests_per_day"] == 1000 and small["tokens_per_day"] == 200000
    many = live_guard.live_plan_numbers("groq", 1500, 2, 20.0)
    per_call = many["est_input_tokens_per_call"] + many["est_output_tokens_per_call"]
    per_day = min(200000 // per_call, 1000)  # the smaller of the token budget and the request budget
    assert many["days_needed"] == -(-1500 // per_day) and not many["fits_in_one_day"]


def test_rate_limit_classification_and_retry_after_parsing():
    c = live_guard.classify_rate_limit
    assert c(RateLimited(MINUTE_429, 7)) == "minute" and c(RateLimited(DAY_429)) == "daily"
    assert c(RateLimited("429 slow down", 4000)) == "daily"  # a very long retry-after means the day's quota is gone
    assert c(ValueError("boom")) is None
    assert live_guard._retry_after(RateLimited("x", 12)) == 12.0
    assert live_guard._retry_after(RateLimited("Please try again in 1m7.5s.")) == pytest.approx(67.5)
    assert live_guard._retry_after(RateLimited("Please try again in 6m43s")) == pytest.approx(403.0)


def test_a_provider_that_keeps_refusing_stops_the_judge_without_crashing(dataset, dirs, fake_extractor, provider):
    provider.minute_failures = 10**6
    result = _live_audit(dataset, dirs)
    judge = result.run["llm_judge"]
    assert judge["stopped_reason"] == "provider_unavailable" and judge["not_judged"] > 0
    assert len(provider.requests) == live_guard.MAX_RATE_WAITS + 1  # it waited, tried again a bounded number of times, and gave up


def test_no_network_is_ever_used(dataset, dirs, fake_extractor, provider):
    # the autouse offline fixture blocks real connections; the fake provider answers everything
    _live_audit(dataset, dirs)
    assert provider.successes > 0


def test_intake_to_groq_end_to_end_on_an_uploaded_file(dataset, tmp_path, fake_extractor, provider):
    import io
    import time

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from datadoctor.api.app import create_app

    app = create_app(runs_dir=tmp_path / "r", demo_dir=tmp_path / "no_demo", reports_dir=tmp_path / "no_reports",
                     cache_dir=tmp_path / "c", llm_cache_path=tmp_path / "llm.db", sse_poll_s=0.05)
    with TestClient(app) as client:
        up = client.post("/api/datasets/upload", files={"file": ("news.csv", dataset.read_bytes(), "text/csv")}).json()
        body = {"dataset_id": up["dataset_id"], "settings": {"llm_provider": "groq", "budget_cap_fraction": 0.2}}
        v = client.post(f"/api/datasets/{up['dataset_id']}/validate", json={"settings": body["settings"]}).json()
        llm = v["llm"]
        assert llm["live"] and llm["max_calls"] == 30 and llm["fits_in_one_day"] is True
        assert llm["message"].startswith("Groq (live). Free on Groq's free plan; rate-limited. Sends the text of up to 30 row(s)")
        assert "paid" not in llm["message"] and "real money" not in llm["message"]
        # without the confirmation nothing is sent
        assert client.post("/api/audits", json=body).status_code == 422 and provider.requests == []
        job = client.post("/api/audits", json={**body, "confirm_live": True}).json()
        for _ in range(4000):
            st = client.get(f"/api/audits/{job['job_id']}").json()
            if st["status"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        assert st["status"] == "complete", st
        ds = job["job_id"]
        live_items = [i for i in client.get(f"/api/{ds}/queue", params={"page_size": 200}).json()["items"] if i["llm_source"] == "live"]
        assert live_items and provider.successes >= len(live_items)
        sample = client.get(f"/api/{ds}/samples/{live_items[0]['sample_id']}").json()
        assert sample["llm_source"] == "live" and sample["llm_rationale"] == "Fake live judgement."
        export = client.post(f"/api/{ds}/export", json={"policy": "reviewed_plus_llm_accepted"}).json()
        corrected = pd.read_csv(io.StringIO(client.get(f"/api/{ds}/files/corrected.csv").text))
        assert export["summary"]["rows_exported"] == len(corrected) and (corrected["label_source"] == "llm_accepted").sum() >= 0
