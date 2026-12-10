"""Routing with an LLM judge on uploaded files: budget fill, live status and provenance. A fake provider, no network."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from datadoctor import service
from datadoctor.router import live_guard, llm_judge
from datadoctor.router.budget_fill import fill_llm_budget, llm_budget
from datadoctor.service import AuditSettings
from test_live_groq_free_plan import dataset, dirs, provider  # noqa: F401  (fixtures)


def _artifact(buckets, fused):
    return SimpleNamespace(route_bucket=np.array(buckets, dtype=object), fused_score=np.array(fused, dtype=float), meta={})


def test_budget_fill_moves_the_highest_scored_human_queue_rows_when_disagreement_routed_none():
    n = 200
    buckets = ["human_queue"] * 30 + ["auto_clear"] * 170
    fused = list(np.linspace(0.1, 0.9, 30)) + [0.0] * 170
    art = _artifact(buckets, fused)
    assert (art.route_bucket == "llm_judge").sum() == 0  # the research router gave the LLM nothing
    info = fill_llm_budget(art, 0.02)
    cap = math.ceil(0.02 * n)
    assert llm_budget(0.02, n) == cap == 4
    moved = np.flatnonzero(art.route_bucket == "llm_judge")
    assert len(moved) == min(cap, 30) > 0
    assert set(moved) == {26, 27, 28, 29}  # highest fused score first
    assert info["moved_from_human_queue"] == 4 and info["selection"] == "top_b"
    assert (art.route_bucket == "human_queue").sum() == 26 and art.meta["router_thresholds"]["budget_fill"] == info


def test_budget_fill_never_exceeds_the_cap_and_keeps_rows_the_router_already_sent():
    art = _artifact(["llm_judge"] * 3 + ["human_queue"] * 50 + ["auto_clear"] * 47, [0.5] * 3 + list(np.linspace(0, 1, 50)) + [0.0] * 47)
    fill_llm_budget(art, 0.05)  # cap = 5, 3 already there
    assert (art.route_bucket == "llm_judge").sum() == 5
    fill_llm_budget(art, 0.05)  # idempotent
    assert (art.route_bucket == "llm_judge").sum() == 5
    small = _artifact(["human_queue"] * 2 + ["auto_clear"] * 98, [0.9, 0.8] + [0.0] * 98)
    fill_llm_budget(small, 0.2)  # cap 20 but only 2 are in the queue
    assert (small.route_bucket == "llm_judge").sum() == 2


def test_default_settings_keep_research_behaviour_and_run_ids(dataset, dirs, fake_extractor):  # noqa: F811
    default = AuditSettings(llm_provider="mock", budget_cap_fraction=0.2)
    assert default.llm_selection == "disagreement"
    assert "llm_selection" not in service.settings_record(default)  # run ids and demo run files do not change
    assert "llm_selection" in service.settings_record(AuditSettings(llm_provider="mock", llm_selection="top_b"))
    with pytest.raises(service.AuditError):
        AuditSettings(llm_selection="nope").validate()


def test_service_top_b_fills_the_budget_and_records_it_in_run_json(dataset, dirs, fake_extractor):  # noqa: F811
    base = service.run_audit(dataset, None, AuditSettings(llm_provider="mock", budget_cap_fraction=0.2), **dirs)
    top = service.run_audit(dataset, None, AuditSettings(llm_provider="mock", budget_cap_fraction=0.2, llm_selection="top_b"), **dirs)
    assert top.run_id != base.run_id and "llm_selection" not in base.run
    n_scored = int(top.run["n_scored"])
    budget = math.ceil(0.2 * n_scored - 1e-9)
    info = top.run["llm_selection"]
    hq_before = base.run["bucket_counts"].get("human_queue", 0)
    got = top.run["bucket_counts"].get("llm_judge", 0)
    assert info["selection"] == "top_b" and info["budget"] == budget
    assert got == info["llm_judge_total"] == min(budget, base.run["bucket_counts"].get("llm_judge", 0) + hq_before)
    assert got >= base.run["bucket_counts"].get("llm_judge", 0) and got > 0
    scores = pd.read_parquet(top.run_dir / "scores.parquet")
    judged = scores[scores["route_bucket"] == "llm_judge"]
    assert (judged["llm_source"] == "mock").all() and (judged["llm_origin"] == "mock").all() and judged["llm_answered_at"].astype(bool).all()
    queue = scores[scores["route_bucket"] == "human_queue"]
    if len(queue) and len(judged) > base.run["bucket_counts"].get("llm_judge", 0):
        moved = judged[~judged["sample_id"].isin(pd.read_parquet(base.run_dir / "scores.parquet").query("route_bucket == 'llm_judge'")["sample_id"])]
        assert moved["fused_score"].min() >= queue["fused_score"].max() - 1e-12  # the most suspicious rows went to the LLM


def _live_top_b(dataset, dirs, **kw):
    settings = AuditSettings(llm_provider="groq", budget_cap_fraction=0.2, llm_selection="top_b")
    return service.run_audit(dataset, None, settings, confirm_live=True, max_llm_calls=500, **dirs, **kw)


def _with_live(fn):
    snaps = []

    def cb(stage, fraction, message):
        return None

    cb.live = snaps.append  # type: ignore[attr-defined]
    return fn(cb), snaps


def test_live_snapshots_count_calls_tokens_and_answers(dataset, dirs, fake_extractor, provider):  # noqa: F811
    result, snaps = _with_live(lambda cb: _live_top_b(dataset, dirs, progress_cb=cb))
    final = snaps[-1]
    judge = result.run["llm_judge"]
    assert final["finished"] and final["provider"] == "groq" and final["model_id"] == judge["model_id"] == "openai/gpt-oss-120b"
    assert final["calls_done"] == provider.successes == judge["usage"]["calls"] > 0
    assert final["planned_calls"] == final["calls_done"] and final["answers_total"] == final["routed"]
    assert final["input_tokens"] > 0 and final["output_tokens"] > 0 and final["eta_seconds"] == 0 and not final["stopped"]
    assert [s["calls_done"] for s in snaps] == sorted(s["calls_done"] for s in snaps)  # progress only goes forward
    assert snaps[0]["calls_done"] < final["calls_done"]
    a = final["answers"][-1]
    assert {"sample_id", "source_id", "text", "given_label", "verdict", "rationale", "origin", "answered_at"} <= set(a)
    assert a["origin"] == "live" and a["rationale"] == "Fake live judgement."
    assert not any("true_label" in x or "is_noisy" in x for x in final["answers"])  # never ground truth


def test_rows_arrive_one_by_one_as_answers_come_in(dataset, dirs, fake_extractor, provider):  # noqa: F811
    result, snaps = _with_live(lambda cb: _live_top_b(dataset, dirs, progress_cb=cb))
    counts = [len(s["answers"]) for s in snaps]
    assert counts == sorted(counts) and max(counts) == snaps[-1]["answers_total"] and len(set(counts)) > 2


def test_a_per_day_429_is_shown_as_a_clean_stop_with_unjudged_rows(dataset, dirs, fake_extractor, provider):  # noqa: F811
    provider.daily_after = 3
    result, snaps = _with_live(lambda cb: _live_top_b(dataset, dirs, progress_cb=cb))
    final = snaps[-1]
    assert final["finished"] and final["stopped"] == "daily_limit" and final["not_judged"] > 0 and final["calls_done"] == 3
    assert final["answers_total"] == 3


def test_a_per_minute_429_is_counted_as_a_wait_and_the_run_still_finishes(dataset, dirs, fake_extractor, provider):  # noqa: F811
    provider.minute_failures = 2
    result, snaps = _with_live(lambda cb: _live_top_b(dataset, dirs, progress_cb=cb))
    assert snaps[-1]["rate_limit_waits"] == 2 and not snaps[-1]["stopped"] and snaps[-1]["calls_done"] == provider.successes


def test_provenance_is_live_then_cached_with_the_model_and_timestamps(dataset, dirs, fake_extractor, provider):  # noqa: F811
    provider.daily_after = 3
    first = _live_top_b(dataset, dirs)  # three answers arrive, then the day's quota is gone
    s1 = pd.read_parquet(first.run_dir / "scores.parquet")
    live = s1[s1["llm_origin"] == "live"]
    assert len(live) == 3 and live["llm_answered_at"].str.startswith("20").all()
    assert (s1[s1["route_bucket"] != "llm_judge"]["llm_origin"] == "").all()
    stamps = dict(zip(live["sample_id"], live["llm_answered_at"]))

    provider.daily_after = None  # tomorrow: the three saved answers are reused, the rest are asked now
    second = _live_top_b(dataset, dirs)
    s2 = pd.read_parquet(second.run_dir / "scores.parquet")
    cached = s2[s2["llm_origin"] == "cached"]
    assert set(cached["sample_id"]) == set(stamps) and (s2["llm_origin"] == "live").sum() == provider.successes - 3
    assert all(cached.set_index("sample_id")["llm_answered_at"].to_dict()[k] >= v[:10] for k, v in stamps.items())
    assert second.run["llm_judge"]["model_id"] == "openai/gpt-oss-120b"


def test_prebuilt_demo_runs_are_not_given_provenance_columns():
    demo = Path(service.__file__).resolve().parents[1] / "demo"
    scores = [p for p in demo.rglob("scores.parquet")]
    assert scores
    for p in scores:
        cols = set(pd.read_parquet(p).columns)
        assert "llm_origin" not in cols and "llm_answered_at" not in cols


def test_the_committed_demo_run_is_untouched_by_the_new_settings():
    demo = Path(service.__file__).resolve().parents[1] / "demo"
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in demo.rglob("run.json")]
    assert runs
    for run in runs:
        assert "llm_selection" not in run["settings"] and "llm_selection" not in run
        assert service.AuditSettings(**run["settings"]).llm_selection == "disagreement"  # it keeps the research rule


# ---- API -----------------------------------------------------------------------------------------------------------------

def _client(tmp_path, reports=None):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from datadoctor.api.app import create_app

    app = create_app(runs_dir=tmp_path / "r", demo_dir=Path(service.__file__).resolve().parents[1] / "demo",
                     reports_dir=reports or tmp_path / "no_reports", cache_dir=tmp_path / "c", llm_cache_path=tmp_path / "llm.db",
                     sse_poll_s=0.05)
    return TestClient(app)


def test_job_endpoint_serves_live_progress_and_rows_and_the_inspector_provenance(dataset, tmp_path, fake_extractor, provider):  # noqa: F811
    import time

    with _client(tmp_path) as client:
        up = client.post("/api/datasets/upload", files={"file": ("news.csv", dataset.read_bytes(), "text/csv")}).json()
        body = {"dataset_id": up["dataset_id"], "settings": {"llm_provider": "groq", "budget_cap_fraction": 0.2}, "confirm_live": True}
        assert client.post(f"/api/datasets/{up['dataset_id']}/validate", json={"settings": body["settings"]}).json()["llm"]["max_calls"] == 30
        job = client.post("/api/audits", json=body).json()
        seen = []
        for _ in range(4000):
            st = client.get(f"/api/audits/{job['job_id']}").json()
            if st.get("live"):
                seen.append((st["live"]["calls_done"], len(st["live"]["answers"])))
            if st["status"] in ("complete", "failed"):
                break
            time.sleep(0.02)
        assert st["status"] == "complete", st
        live = st["live"]
        assert live["finished"] and live["planned_calls"] == 30 == live["calls_done"] and live["answers_total"] == 30
        assert live["input_tokens"] > 0 and live["model_id"] == "openai/gpt-oss-120b" and live["answers"][0]["verdict"]
        assert seen and seen[-1][0] == 30
        ds = job["job_id"]
        items = client.get(f"/api/{ds}/queue", params={"page_size": 200}).json()["items"]
        live_items = [i for i in items if i["llm_origin"] == "live"]
        assert len(live_items) == 30 and {i["llm_source"] for i in live_items} == {"live"}
        sample = client.get(f"/api/{ds}/samples/{live_items[0]['sample_id']}").json()
        assert sample["llm_origin"] == "live" and sample["llm_model_id"] == "openai/gpt-oss-120b" and sample["llm_answered_at"]
        # the settings the run was made with are recorded
        assert client.get(f"/api/{ds}/summary").status_code == 200


def test_mock_audits_report_mock_origin_and_the_default_selection_is_top_b(dataset, tmp_path, fake_extractor):
    import time

    with _client(tmp_path) as client:
        up = client.post("/api/datasets/upload", files={"file": ("news.csv", dataset.read_bytes(), "text/csv")}).json()
        job = client.post("/api/audits", json={"dataset_id": up["dataset_id"], "settings": {"llm_provider": "mock", "budget_cap_fraction": 0.2}}).json()
        for _ in range(4000):
            st = client.get(f"/api/audits/{job['job_id']}").json()
            if st["status"] in ("complete", "failed"):
                break
            time.sleep(0.02)
        assert st["status"] == "complete"
        ds = job["job_id"]
        run = json.loads((tmp_path / "r" / ds / "run.json").read_text(encoding="utf-8"))
        items = client.get(f"/api/{ds}/queue", params={"page_size": 200}).json()["items"]
        mock = [i for i in items if i["llm_origin"] == "mock"]
        assert len(mock) == 30  # the full budget, from the human queue
        assert run["llm_selection"]["selection"] == "top_b"
        sample = client.get(f"/api/{ds}/samples/{mock[0]['sample_id']}").json()
        assert sample["llm_origin"] == "mock" and sample["llm_source"] == "mock"


def test_routing_evidence_is_read_from_the_report_when_present_and_absent_otherwise(tmp_path):
    reports = tmp_path / "reports" / "paper"
    reports.mkdir(parents=True)
    (reports / "paper_results.md").write_text(
        "## 6. Routing\n\n### Equal-size routing strategies\n\n| Equal-size strategy | Precision +/- 95% CI half-width | Recall +/- 95% CI half-width |\n"
        "| --- | --- | --- |\n| Disagreement | 0.1234 +/- 0.0092 | 0.0114 +/- 0.0002 |\n| Top-B RRF | 0.5678 +/- 0.0676 | 0.0137 +/- 0.0003 |\n"
        "| Random-B | 0.25 +/- 0.07 | 0.0068 +/- 0.0002 |\n\n### Other\n", encoding="utf-8")
    with _client(tmp_path, reports=tmp_path / "reports") as client:
        ev = client.get("/api/llm/routing-evidence").json()
    assert ev["available"] and ev["disagreement"]["precision"] == 0.1234 and ev["top_b"]["precision"] == 0.5678
    with _client(tmp_path / "x") as client:
        assert client.get("/api/llm/routing-evidence").json() == {"available": False, "source": None, "disagreement": None, "top_b": None}


def test_the_prebuilt_demo_still_refuses_a_live_llm_with_409(tmp_path):
    with _client(tmp_path) as client:
        demos = client.get("/api/demo").json()["demos"]
        assert demos
        r = client.post(f"/api/{demos[0]['ds']}/llm/live", json={"provider": "groq", "confirm_live": True})
        assert r.status_code == 409 and r.json()["code"] == "live_llm_unavailable_for_prebuilt_run"
