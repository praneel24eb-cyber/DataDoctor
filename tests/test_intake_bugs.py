"""Known intake/live-LLM bugs (each with a regression test). Offline: no network, no LLM call."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from datadoctor import service  # noqa: E402
from datadoctor.api.app import create_app  # noqa: E402
from datadoctor.router import llm_judge  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo"
PREBUILT = "ag_news_asym20_seed42"
CODE = "live_llm_unavailable_for_prebuilt_run"


@pytest.fixture
def prebuilt_client(tmp_path, monkeypatch):
    if not (DEMO_DIR / PREBUILT / "run.json").exists():
        pytest.skip("the committed AG News demo is not present")
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=DEMO_DIR, reports_dir=tmp_path / "none", cache_dir=tmp_path / "cache",
                     llm_cache_path=tmp_path / "llm.db")
    with TestClient(app) as client:
        yield client


@pytest.fixture
def no_llm(monkeypatch):
    """Any attempt to reach an LLM, or even to look up a provider key, fails the test."""
    calls: List[str] = []

    def boom(*a, **k):
        calls.append("live completion")
        raise AssertionError("an LLM call was attempted")

    monkeypatch.setattr(llm_judge, "_live_completion", boom)
    return calls


def test_live_llm_run_on_a_prebuilt_demo_is_a_409_with_a_stable_code(prebuilt_client, no_llm):
    r = prebuilt_client.post(f"/api/{PREBUILT}/llm/live", json={"provider": "groq", "confirm_live": True})
    assert r.status_code == 409, r.text
    body = r.json()
    assert body["code"] == CODE and "prebuilt" in body["detail"].lower() and "Data Intake" in body["detail"]
    assert no_llm == []


def test_live_llm_plan_on_a_prebuilt_demo_is_the_same_409(prebuilt_client, no_llm):
    r = prebuilt_client.get(f"/api/{PREBUILT}/llm/plan", params={"provider": "groq"})
    assert r.status_code == 409 and r.json()["code"] == CODE
    assert no_llm == []


def test_summary_marks_a_prebuilt_run_so_the_ui_can_disable_the_action(prebuilt_client):
    assert prebuilt_client.get(f"/api/{PREBUILT}/summary").json()["prebuilt"] is True


def test_service_refuses_live_runs_on_a_prebuilt_run_without_touching_column_mapping(no_llm):
    run_dir = DEMO_DIR / PREBUILT
    if not run_dir.exists():
        pytest.skip("the committed AG News demo is not present")
    with pytest.raises(service.LiveLLMUnavailableForPrebuiltRun):
        service.plan_live_llm(run_dir, "groq")
    with pytest.raises(service.LiveLLMUnavailableForPrebuiltRun):
        service.run_live_llm(run_dir, "groq", confirm_live=True)
    assert no_llm == []


def test_a_normal_upload_run_is_not_prebuilt(tmp_path, fake_extractor):
    from conftest import FIXTURE_INPUTS

    result = service.run_audit(FIXTURE_INPUTS / "clean.csv", None, service.AuditSettings(llm_provider="mock"),
                               runs_dir=tmp_path / "runs", cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db")
    assert service.run_is_prebuilt(result.run) is False
    plan = service.plan_live_llm(result.run_dir, "groq", llm_cache_path=tmp_path / "llm.db")  # a plan, not an error
    assert plan.provider == "groq"
