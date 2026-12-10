"""P5: the LLM judge in the product (provider status, live opt-in, planning, badges).

No test reaches a real LLM: live completions are replaced by a local fake, and the
autouse offline fixture hides real API keys and .env files.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from datadoctor import service
from datadoctor.cli import app
from datadoctor.review.report import MOCK_BADGE
from datadoctor.router import llm_config, llm_judge
from datadoctor.service import AuditSettings

FAKE_KEY = "test-key-not-a-real-secret-123"
WORDS = ("market", "stocks", "goal", "team", "court", "vote", "orbit", "rocket", "season", "profit")


@pytest.fixture
def dirs(tmp_path):
    return {"runs_dir": tmp_path / "runs", "cache_dir": tmp_path / "cache", "llm_cache_path": tmp_path / "llm.db"}


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(1)
    n = 150
    path = tmp_path / "news.csv"
    pd.DataFrame(
        {
            "text": [" ".join(rng.choice(WORDS, 10)) + f" story {i}" for i in range(n)],
            "label": [("x", "y", "z")[i % 3] for i in range(n)],
        }
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def fake_live(monkeypatch):
    """A live provider that is 'configured' (fake key, SDK present) but answers locally."""
    calls = {"completions": 0, "acquire": 0}

    def completion(provider, model_id, prompt, temperature=0.0, **kwargs):
        calls["completions"] += 1
        return json.dumps({"label": "y", "confidence": 0.9, "rationale": "Fake live judgement."}), 120, 30

    def acquire(self):
        calls["acquire"] += 1
        return 0.0

    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setattr(service, "_sdk_installed", lambda module: True)
    monkeypatch.setattr(llm_judge, "_live_completion", completion)
    monkeypatch.setattr(llm_config.TokenBucketRateLimiter, "acquire", acquire)
    return calls


def _mock_audit(path, dirs):
    return service.run_audit(path, None, AuditSettings(llm_provider="mock"), **dirs)


# --- provider status ----------------------------------------------------------------------


def test_without_a_key_live_providers_are_off_with_an_explanation():
    statuses = {s["provider"]: s for s in service.llm_provider_status()}
    assert statuses["mock"]["available"] and statuses["none"]["available"]
    for name, key in (("groq", "GROQ_API_KEY"), ("gemini", "GEMINI_API_KEY")):
        assert not statuses[name]["available"]
        assert key in statuses[name]["reason"] and ".env" in statuses[name]["reason"]
    assert statuses["groq"]["max_rpm"] == 28


def test_key_in_dotenv_is_found_but_never_exposed(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f'# local secrets\nexport GROQ_API_KEY="{FAKE_KEY}"\nOTHER=1\n', encoding="utf-8")
    monkeypatch.setenv("DATADOCTOR_DOTENV", str(env))
    monkeypatch.setattr(service, "_sdk_installed", lambda module: False)
    status = service.llm_provider_status("groq")
    assert status["key_source"] == ".env" and not status["available"] and "SDK" in status["reason"]
    monkeypatch.setattr(service, "_sdk_installed", lambda module: True)
    status = service.llm_provider_status("groq")
    assert status["available"] and FAKE_KEY not in json.dumps(service.llm_provider_status())


def test_live_audit_without_a_key_stops_before_any_work(dataset, dirs, fake_extractor):
    with pytest.raises(service.AuditError, match="GROQ_API_KEY"):
        service.run_audit(dataset, None, AuditSettings(llm_provider="groq"), confirm_live=True, **dirs)
    assert fake_extractor.calls == []


def test_live_audit_needs_confirmation(dataset, dirs, fake_extractor, fake_live):
    with pytest.raises(service.AuditError, match="confirm_live"):
        service.run_audit(dataset, None, AuditSettings(llm_provider="groq"), **dirs)
    assert fake_live["completions"] == 0


# --- planning ------------------------------------------------------------------------------


def test_audit_records_routing_keys_and_plan_counts_them(dataset, dirs, fake_extractor):
    result = _mock_audit(dataset, dirs)
    scores = service.load_run(result.run_dir).scores
    routed = set(scores.loc[scores["route_bucket"] == "llm_judge", "sample_id"])
    routing = result.run["llm_routing"]
    assert routed and {k["sample_id"] for k in routing["keys"]} == routed
    plan = service.plan_live_llm(result.run_dir, "groq", llm_cache_path=dirs["llm_cache_path"])
    assert not plan.available and "GROQ_API_KEY" in plan.message  # planning still works without a key
    assert plan.routed == plan.judged == len(routed) and plan.cached == 0 and plan.planned_calls == len(routed)
    assert plan.max_rpm == 28 and plan.estimated_seconds >= 60 * len(routed) / 28 - 0.1  # the free plan's token limit can make it longer
    assert plan.budget_cap_fraction == 0.02 and plan.n_scored == result.run["n_scored"]


def test_plan_keys_match_the_judge_cache_keys(dataset, dirs, fake_extractor):
    """The mock run caches its judgements; planning the mock provider again must find every one (same keys)."""
    result = _mock_audit(dataset, dirs)
    from datadoctor.router.sqlite_cache import LLMCacheDB

    routing = result.run["llm_routing"]
    phash = llm_judge.prompt_hash_for(routing["prompt_mode"], routing["reference_pool_degraded"], 0.0)
    db = LLMCacheDB(dirs["llm_cache_path"])
    hits = [db.get(k["sample_sha1"], k["medoids_hash"], "deterministic-mock-v1", routing["effective_prompt_mode"], prompt_hash=phash)
            for k in routing["keys"]]
    assert hits and all(h is not None for h in hits)


def test_many_class_reference_limit_keys_match_too(tmp_path, dirs, fake_extractor):
    rng = np.random.default_rng(2)
    n_classes, per = 24, 8
    path = tmp_path / "many.csv"
    pd.DataFrame(
        {
            "text": [" ".join(rng.choice(WORDS, 9)) + f" c{c} {i}" for c in range(n_classes) for i in range(per)],
            "label": [f"class_{c:02d}" for c in range(n_classes) for _ in range(per)],
        }
    ).to_csv(path, index=False)
    result = _mock_audit(path, dirs)
    routing = result.run["llm_routing"]
    assert routing["keys"]
    from datadoctor.router.sqlite_cache import LLMCacheDB

    phash = llm_judge.prompt_hash_for(routing["prompt_mode"], routing["reference_pool_degraded"], 0.0)
    db = LLMCacheDB(dirs["llm_cache_path"])
    assert all(db.get(k["sample_sha1"], k["medoids_hash"], "deterministic-mock-v1", routing["effective_prompt_mode"], prompt_hash=phash)
               for k in routing["keys"])


# --- live run (faked locally) -------------------------------------------------------------


def test_live_run_refuses_without_confirmation(dataset, dirs, fake_extractor, fake_live):
    result = _mock_audit(dataset, dirs)
    with pytest.raises(service.AuditError, match="Nothing was sent"):
        service.run_live_llm(result.run_dir, "groq", llm_cache_path=dirs["llm_cache_path"], cache_dir=dirs["cache_dir"])
    assert fake_live["completions"] == 0


def test_live_run_makes_exactly_the_planned_calls(dataset, dirs, fake_extractor, fake_live):
    source = _mock_audit(dataset, dirs)
    scores = service.load_run(source.run_dir).scores
    sid = int(scores.loc[scores["split"] == "train", "sample_id"].iloc[0])
    service.record_decision(source.run_dir, sid, "confirm_original", note="looks fine")
    plan = service.plan_live_llm(source.run_dir, "groq", llm_cache_path=dirs["llm_cache_path"])
    assert plan.available and plan.planned_calls > 0
    fake_live["acquire"] = 0  # the mock audit above also went through the limiter

    live = service.run_live_llm(source.run_dir, "groq", confirm_live=True, llm_cache_path=dirs["llm_cache_path"], cache_dir=dirs["cache_dir"])
    assert fake_live["completions"] == plan.planned_calls
    assert fake_live["acquire"] == plan.planned_calls  # every live call went through the rate limiter
    assert live.run_id != source.run_id and live.run["llm_provider_effective"] == "groq"
    usage = live.run["llm_judge"]["usage"]
    assert usage["calls"] == plan.planned_calls and usage["virtual_cost_usd"] > 0  # cost accounting
    live_scores = service.load_run(live.run_dir).scores
    judged = live_scores.loc[live_scores["route_bucket"] == "llm_judge"]
    assert (judged["llm_source"] == "live").all() and (judged["llm_rationale"] == "Fake live judgement.").all()
    assert len(judged) <= int(np.ceil(0.02 * live.run["n_scored"])) + 1  # the 2% cap still applies
    copied = service.list_decisions(live.run_dir)
    assert len(copied) == 1 and copied[0]["sample_id"] == sid and "copied from run" in copied[0]["note"]
    md = (live.run_dir / "exports" / "report.md").read_text(encoding="utf-8")
    assert "Virtual cost" in md and "LLM rationales in this run come from the mock client" not in md

    again = service.plan_live_llm(source.run_dir, "groq", llm_cache_path=dirs["llm_cache_path"])
    assert again.cached == again.judged and again.planned_calls == 0  # now all cached


def test_live_run_never_exceeds_the_confirmed_calls(dataset, dirs, fake_extractor, fake_live):
    source = _mock_audit(dataset, dirs)
    plan = service.plan_live_llm(source.run_dir, "groq", llm_cache_path=dirs["llm_cache_path"])
    assert plan.planned_calls >= 1
    with pytest.raises(service.AuditError, match="Nothing was sent"):
        service.run_live_llm(source.run_dir, "groq", confirm_live=True, max_calls=plan.planned_calls - 1,
                             llm_cache_path=dirs["llm_cache_path"], cache_dir=dirs["cache_dir"])
    assert fake_live["completions"] == 0


def test_live_run_refuses_a_changed_input(dataset, dirs, fake_extractor, fake_live):
    source = _mock_audit(dataset, dirs)
    dataset.write_text(dataset.read_text(encoding="utf-8") + "extra row text here,x\n", encoding="utf-8")
    with pytest.raises(service.AuditError, match="changed since it was audited"):
        service.run_live_llm(source.run_dir, "groq", confirm_live=True, llm_cache_path=dirs["llm_cache_path"], cache_dir=dirs["cache_dir"])
    assert fake_live["completions"] == 0


# --- mock badge ----------------------------------------------------------------------------


def test_mock_runs_always_carry_the_mock_label(dataset, dirs, fake_extractor):
    result = _mock_audit(dataset, dirs)
    scores = service.load_run(result.run_dir).scores
    judged = scores.loc[scores["route_bucket"] == "llm_judge"]
    assert len(judged) and (judged["llm_source"] == "mock").all()
    assert set(scores.loc[scores["route_bucket"] != "llm_judge", "llm_source"]) == {"none"}
    html = (result.run_dir / "exports" / "report.html").read_text(encoding="utf-8")
    assert MOCK_BADGE in html


# --- CLI --------------------------------------------------------------------------------------


def test_cli_llm_status_and_plan(dataset, dirs, fake_extractor):
    runner = CliRunner()
    out = runner.invoke(app, ["llm-status"])
    assert out.exit_code == 0 and "GROQ_API_KEY" in out.output
    result = _mock_audit(dataset, dirs)
    out = runner.invoke(app, ["live-llm", str(result.run_dir), "--provider", "groq", "--llm-cache", str(dirs["llm_cache_path"])])
    assert out.exit_code == 1 and "GROQ_API_KEY" in out.output and "Traceback" not in out.output


def test_cli_live_llm_plans_without_sending(dataset, dirs, fake_extractor, fake_live):
    result = _mock_audit(dataset, dirs)
    out = CliRunner().invoke(app, ["live-llm", str(result.run_dir), "--provider", "groq", "--llm-cache", str(dirs["llm_cache_path"])])
    assert out.exit_code == 0, out.output
    assert "live call(s) are planned" in out.output and "Nothing was sent" in out.output
    assert fake_live["completions"] == 0 and FAKE_KEY not in out.output
