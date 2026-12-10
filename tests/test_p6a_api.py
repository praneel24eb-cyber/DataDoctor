"""P6a: the local FastAPI layer (datadoctor/api) behind the web UI.

Runs against the synthetic dev demo (Benchmark mode, built offline with
scripts/build_demo.py) and a Real-Use audit of a P2 fixture file.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator, List

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import FIXTURE_INPUTS, HashExtractor  # noqa: E402
from datadoctor import service  # noqa: E402
from datadoctor.api.app import create_app, dataset_of  # noqa: E402
from datadoctor.api.core import FORBIDDEN_KEYS, FORBIDDEN_PREFIXES, MODE_HEADER, strip_ground_truth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_demo  # noqa: E402

DEMO = build_demo.DEV_DEMO_NAME
REAL_USE_HEADERS = {MODE_HEADER: "real-use"}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    """The dev demo plus one Real-Use audit, built once for the module (offline, PCA map)."""
    root = tmp_path_factory.mktemp("p6a")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(service, "UMAP_MIN_ROWS", 10**9)
        mp.setattr(service, "_extract", HashExtractor())
        mp.setenv("HF_HUB_OFFLINE", "1")
        demo_dir = root / "demo"
        build_demo.build_dev_demo(demo_dir, n_train=240, n_test=60, llm_cache_path=root / "demo_llm.db")
        real = service.run_audit(FIXTURE_INPUTS / "clean.csv", None, service.AuditSettings(llm_provider="mock"),
                                 runs_dir=root / "real_runs", cache_dir=root / "cache", llm_cache_path=root / "llm.db")
    return {"root": root, "demo_dir": demo_dir, "real_dir": Path(real.run_dir), "real_ds": Path(real.run_dir).name}


@pytest.fixture
def client(built, tmp_path, fake_extractor) -> Iterator[TestClient]:
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=built["demo_dir"], reports_dir=tmp_path / "no_reports",
                     cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db",
                     extra={built["real_ds"]: built["real_dir"]}, sse_poll_s=0.05)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def reports_client(built, tmp_path, fake_extractor) -> Iterator[TestClient]:
    """A client whose reports_dir holds a tiny research output (method_results.csv and friends)."""
    rep = tmp_path / "reports"
    (rep / "stats").mkdir(parents=True)
    (rep / "figures").mkdir()
    (rep / "method_results.csv").write_text(
        "dataset,noise_type,noise_rate,seed,method,eta_hat,eta_true,eta_abs_error,auroc,auprc,precision_at_1pct\n"
        "d,asymmetric,0.2,42,rrf_v1_v2_v3,0.21,0.2,0.01,0.9,0.7,1.0\n"
        "d,asymmetric,0.2,42,v1,0.21,0.2,0.01,0.8,0.6,0.9\n"
        "d,asymmetric,0.2,43,rrf_v1_v2_v3,0.19,0.2,0.01,0.91,0.71,1.0\n", encoding="utf-8")
    (rep / "stats" / "paired_vs_datadoctor.csv").write_text("dataset,metric,method,mean_difference\nd,auroc,v1,0.1\n", encoding="utf-8")
    (rep / "run_manifest.json").write_text(json.dumps({"seeds": [42, 43]}), encoding="utf-8")
    (rep / "figures" / "detection_auroc.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=built["demo_dir"], reports_dir=rep, cache_dir=tmp_path / "cache")
    with TestClient(app) as c:
        yield c


def _forbidden_keys(value: Any, path: str = "") -> List[str]:
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and (k in FORBIDDEN_KEYS or k.startswith(FORBIDDEN_PREFIXES) or "oracle" in k.lower()):
                found.append(f"{path}.{k}")
            found += _forbidden_keys(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            found += _forbidden_keys(v, f"{path}[{i}]")
    return found


def _get_paths(app) -> List[str]:
    return sorted(p for p, ops in app.openapi()["paths"].items() if "get" in ops and "/events" not in p)


def _fill(path: str, ds: str, sample_id: int, job_id: str = "nope", dataset_id: str = "nope") -> str:
    return (path.replace("{ds}", ds).replace("{sample_id}", str(sample_id)).replace("{group_id}", "0")
            .replace("{job_id}", job_id).replace("{dataset_id}", dataset_id).replace("{name}", "run.json"))


def _first_flagged(c: TestClient, ds: str, headers=None) -> int:
    page = c.get(f"/api/{ds}/queue", params={"page_size": 1}, headers=headers or {}).json()
    return int(page["items"][0]["sample_id"])


def _wait(c: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = c.get(f"/api/audits/{job_id}").json()
        if state["status"] in ("complete", "failed", "cancelled", "interrupted"):
            return state
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {state}")


# ---------------------------------------------------------------------------
# Real-Use rule (the golden rule): no ground truth or oracle metrics, on every endpoint
# ---------------------------------------------------------------------------


def test_strip_ground_truth_removes_nested_keys():
    data = {"a": 1, "true_label": 2, "items": [{"is_noisy": True, "x": {"precision_at_1pct": 1, "y": 2}}], "eta_true": 0.2}
    assert strip_ground_truth(data) == {"a": 1, "items": [{"x": {"y": 2}}]}


def test_dataset_of_skips_fixed_routes():
    assert dataset_of("/api/dev_synthetic/summary") == "dev_synthetic"
    assert dataset_of("/api/benchmark/results") is None
    assert dataset_of("/api/health") is None


@pytest.mark.parametrize("which", ["benchmark_demo_in_real_use_view", "real_use_run"])
def test_every_get_endpoint_hides_ground_truth_in_real_use(client, built, which):
    if which == "real_use_run":
        ds, headers = built["real_ds"], {}
    else:
        ds, headers = DEMO, REAL_USE_HEADERS
    sid = _first_flagged(client, ds, headers)
    checked = 0
    for path in _get_paths(client.app):
        url = _fill(path, ds, sid)
        r = client.get(url, headers=headers)
        assert r.status_code < 500, (url, r.text)
        if r.headers.get("content-type", "").startswith("application/json"):
            assert not _forbidden_keys(r.json()), (url, _forbidden_keys(r.json()))
            checked += 1
    assert checked >= 30
    # The view switch is honest: the Real-Use run cannot be "upgraded" to Benchmark by the client.
    s = client.get(f"/api/{ds}/samples/{sid}", headers={MODE_HEADER: "benchmark"}).json()
    if which == "real_use_run":
        assert "is_noisy" not in s and "true_label" not in s


def test_benchmark_view_shows_ground_truth(client):
    summary = client.get(f"/api/{DEMO}/summary").json()
    assert summary["mode"] == "benchmark" and summary["true_noise_rate"] == pytest.approx(0.2, abs=0.05)
    assert summary["dev_data"] is True and "synthetic" in summary["banner"].lower()
    item = client.get(f"/api/{DEMO}/queue", params={"page_size": 5}).json()["items"][0]
    assert "is_noisy" in item and "true_label_name" in item
    assert client.get(f"/api/{DEMO}/routing/summary").json()["per_bucket_true_noise_rate"]
    om = summary["oracle_metrics"]
    assert 0.5 < om["auroc"] <= 1 and 0 < om["auprc"] <= 1 and 0 <= om["precision_at_5pct"] <= 1


def test_queue_items_carry_hygiene_flags(client):
    leaks = client.get(f"/api/{DEMO}/hygiene/issues", params={"issue": "exact_dup"}).json()["items"]
    sid = leaks[0]["sample_id_i"]
    items = client.get(f"/api/{DEMO}/queue", params={"q": str(sid)}).json()["items"]
    item = next(i for i in items if i["sample_id"] == sid)
    assert "exact_dup" in item["hygiene_issues"]


def test_real_use_view_of_benchmark_demo_reports_estimates_only(client):
    b = client.get(f"/api/{DEMO}/budget", params={"fraction": 0.05}, headers=REAL_USE_HEADERS).json()
    assert b["k"] > 0 and b["estimated_errors_found"] > 0 and "Estimated" in b["estimate_note"]
    assert "errors_found" not in b and "precision" not in b and not b["curve_available"]
    bench = client.get(f"/api/{DEMO}/budget", params={"fraction": 0.05}).json()
    assert bench["errors_found"] >= 0 and 0 <= bench["precision"] <= 1 and bench["curve_available"]
    assert bench["points"][0]["fraction"] == 0.0 and bench["points"][0]["accuracy_oracle_fix"] is not None


def test_real_use_run_budget_curve_uses_given_labels(client, built):
    b = client.get(f"/api/{built['real_ds']}/budget", params={"fraction": 0.1}).json()
    assert "errors_found" not in b
    if b["curve_available"]:
        assert all(p.get("accuracy_oracle_fix") is None for p in b["points"])
        assert "true labels" not in (b["wording"] or "")


# ---------------------------------------------------------------------------
# system, demos, sessions
# ---------------------------------------------------------------------------


def test_health_config_and_demos(client, built):
    assert client.get("/api/health").json()["status"] == "ok"
    cfg = client.get("/api/config").json()
    assert cfg["default_ds"] == DEMO and cfg["mode_header"] == MODE_HEADER and not cfg["reports_available"]
    demos = client.get("/api/demo").json()
    assert demos["default"] == DEMO and demos["demos"][0]["dev_data"] is True
    sessions = client.get("/api/sessions").json()
    assert built["real_ds"] in {s["ds"] for s in sessions["items"]}
    assert DEMO not in {s["ds"] for s in sessions["items"]}


def test_demo_is_reviewed_on_a_copy_and_reset_restores_it(client, built):
    source_db = built["demo_dir"] / DEMO / "review.sqlite"
    before = hashlib.sha256(source_db.read_bytes()).hexdigest()
    sid = _first_flagged(client, DEMO)
    assert client.post(f"/api/{DEMO}/decisions", json={"sample_id": sid, "decision": "confirm_original"}).status_code == 200
    assert client.get(f"/api/{DEMO}/decisions").json()["total"] == 1
    assert hashlib.sha256(source_db.read_bytes()).hexdigest() == before
    assert client.post(f"/api/demo/{DEMO}/reset").status_code == 200
    assert client.get(f"/api/{DEMO}/decisions").json()["total"] == 0


def test_unknown_dataset_and_paths(client):
    assert client.get("/api/no_such_run/summary").status_code == 404
    assert client.get("/api/..%2F..%2Fetc/summary").status_code == 404
    assert client.get("/api/nothing/here/at/all").status_code == 404
    r = client.get(f"/api/{DEMO}/files/..%2Frun.json")
    assert r.status_code == 404
    assert client.get("/review").status_code == 200  # SPA fallback (placeholder page until P6b)


def test_llm_providers_without_keys(client):
    items = {p["provider"]: p for p in client.get("/api/llm/providers").json()["items"]}
    assert items["mock"]["available"] and not items["mock"]["live"]
    assert not items["groq"]["available"]


def test_live_llm_endpoint_refuses_without_key_and_confirmation(client, built):
    # A prebuilt demo has no input file: a coded 409 (details in tests/test_intake_bugs.py).
    r = client.post(f"/api/{DEMO}/llm/live", json={"provider": "groq", "confirm_live": True})
    assert r.status_code == 409 and r.json()["code"] == "live_llm_unavailable_for_prebuilt_run"
    # An uploaded run without a key is a plain 422.
    r = client.post(f"/api/{built['real_ds']}/llm/live", json={"provider": "groq", "confirm_live": True})
    assert r.status_code == 422
    assert client.get("/api/audits").json()["total"] == 0


# ---------------------------------------------------------------------------
# overview and analysis
# ---------------------------------------------------------------------------


def test_overview_numbers_agree(client):
    s = client.get(f"/api/{DEMO}/summary").json()
    assert s["n_train"] == 240
    assert sum(s["bucket_counts"].values()) == s["n_train"] and s["n_rows"] == s["n_train"] + s["n_test"]
    d = client.get(f"/api/{DEMO}/distributions").json()
    assert sum(l["count"] for l in d["labels"]) == s["n_rows"]
    assert sum(d["score_histogram"]["counts"]) == s["n_scored"]
    conf = client.get(f"/api/{DEMO}/confusions").json()
    assert sum(map(sum, conf["matrix"])) == conf["n"]


def test_routing_and_views(client):
    r = client.get(f"/api/{DEMO}/routing/summary").json()
    assert r["llm_calls_used"] <= r["send_all_calls"] and r["mock_llm"] is True
    corr = client.get(f"/api/{DEMO}/views/correlations").json()
    assert len(corr["matrix"]) == len(corr["views"])
    sc = client.get(f"/api/{DEMO}/views/scatter", params={"x": "v1", "y": "v2", "max_points": 100}).json()
    assert len(sc["points"]) <= 100 + 50
    assert client.get(f"/api/{DEMO}/views/scatter", params={"x": "bogus", "y": "v2"}).status_code == 422


def test_hygiene_endpoints(client):
    h = client.get(f"/api/{DEMO}/hygiene/summary").json()
    assert h["counts"]["exact_dup"] >= 1 and h["counts"]["cross_split_leak"] >= 1
    issues = client.get(f"/api/{DEMO}/hygiene/issues", params={"issue": "cross_split_leak"}).json()
    assert issues["total"] == h["counts"]["cross_split_leak"]
    assert client.get(f"/api/{DEMO}/hygiene/issues", params={"issue": "nonsense"}).status_code == 422


# ---------------------------------------------------------------------------
# review workflow
# ---------------------------------------------------------------------------


def test_queue_pagination_filters_and_sorting(client):
    full = client.get(f"/api/{DEMO}/queue", params={"page_size": 500}).json()
    assert full["total"] == 240
    scores = [i["fused_score"] for i in full["items"]]
    assert scores == sorted(scores, reverse=True)
    p1 = client.get(f"/api/{DEMO}/queue", params={"page_size": 10}).json()
    p2 = client.get(f"/api/{DEMO}/queue", params={"page_size": 10, "page": 2}).json()
    assert [i["sample_id"] for i in p1["items"] + p2["items"]] == [i["sample_id"] for i in full["items"][:20]]
    auto = client.get(f"/api/{DEMO}/queue", params={"bucket": "auto_flag"}).json()
    assert auto["total"] == full["bucket_counts"].get("auto_flag", 0)
    assert all(i["route_bucket"] == "auto_flag" for i in auto["items"])
    assert all(len(i["text"]) <= 300 for i in full["items"])
    cls = full["items"][0]["given_label_name"]
    assert all(i["given_label_name"] == cls for i in client.get(f"/api/{DEMO}/queue", params={"class": cls}).json()["items"])
    assert client.get(f"/api/{DEMO}/queue", params={"sort": "text"}).status_code == 422
    assert client.get(f"/api/{DEMO}/queue", params={"page_size": 501}).status_code == 422
    assert client.get(f"/api/{DEMO}/queue", params={"page": 0}).status_code == 422


def test_sample_inspector_explains_the_flag(client):
    sid = _first_flagged(client, DEMO)
    s = client.get(f"/api/{DEMO}/samples/{sid}").json()
    assert s["why_flagged"] and "percentile" in s["why_flagged"][0]
    assert {v["view"] for v in s["views"]} == {"v1", "v2", "v2_B", "v3"}
    assert len(s["neighbours"]) == 5
    nb = client.get(f"/api/{DEMO}/neighbours/{sid}").json()
    assert nb["agreeing_with_given"] == sum(1 for n in nb["items"] if n["label_name"] == s["given_label_name"])
    assert client.get(f"/api/{DEMO}/samples/999999").status_code == 404


def test_decisions_round_trip_and_queue_navigation(client):
    names = client.get(f"/api/{DEMO}/summary").json()["class_names"]
    q = client.get(f"/api/{DEMO}/queue", params={"page_size": 3}).json()["items"]
    a, b, c3 = (i["sample_id"] for i in q)
    pos = client.get(f"/api/{DEMO}/queue/position", params={"sample_id": a}).json()
    assert pos["index"] == 0 and pos["next_id"] == b and pos["next_unreviewed_id"] == b

    r = client.post(f"/api/{DEMO}/decisions", json={"sample_id": a, "decision": "accept_suggestion", "reviewer": "ann"})
    assert r.status_code == 200 and r.json()["final_label"] is not None
    other = next(n for n in names if n != q[1]["given_label_name"])
    r = client.post(f"/api/{DEMO}/decisions", json={"sample_id": b, "decision": "custom_label", "final_label_name": other})
    assert r.status_code == 200 and r.json()["final_label_name"] == other
    assert client.post(f"/api/{DEMO}/decisions", json={"sample_id": c3, "decision": "custom_label", "final_label_name": "zzz"}).status_code == 422
    assert client.post(f"/api/{DEMO}/decisions", json={"sample_id": c3, "decision": "custom_label"}).status_code == 422
    assert client.post(f"/api/{DEMO}/decisions", json={"sample_id": c3, "decision": "maybe"}).status_code == 422

    pos = client.get(f"/api/{DEMO}/queue/position", params={"sample_id": a}).json()
    assert pos["next_unreviewed_id"] == c3
    statuses = {i["sample_id"]: i["decision_status"] for i in client.get(f"/api/{DEMO}/queue", params={"page_size": 3}).json()["items"]}
    assert statuses[b] == "changed" and statuses[c3] == "unreviewed"
    unrev = client.get(f"/api/{DEMO}/queue", params={"decision": "unreviewed", "page_size": 500}).json()
    assert a not in {i["sample_id"] for i in unrev["items"]} and unrev["total"] == 238
    dec = client.get(f"/api/{DEMO}/decisions").json()
    assert dec["total"] == 2 and dec["summary"]["samples_decided"] == 2 and dec["summary"]["reviewers"] == ["ann"]
    hist = client.get(f"/api/{DEMO}/samples/{b}").json()["history"]
    assert hist[0]["decision"] == "custom_label"


def test_embedding_map_keeps_every_flagged_point_when_sampling(client):
    full = client.get(f"/api/{DEMO}/embedding-map", params={"max_points": 50000}).json()
    assert full["returned"] == full["total"] and not full["sampled"]
    flagged = {p["sample_id"] for p in full["points"] if p["flagged"]}
    small = client.get(f"/api/{DEMO}/embedding-map", params={"max_points": max(100, len(flagged) + 10)}).json()
    assert small["sampled"] and flagged <= {p["sample_id"] for p in small["points"]}
    only = client.get(f"/api/{DEMO}/embedding-map", params={"bucket": "auto_flag"}).json()
    assert all(p["route_bucket"] == "auto_flag" for p in only["points"])


# ---------------------------------------------------------------------------
# export and report
# ---------------------------------------------------------------------------


def test_export_preview_matches_export(client):
    sid = _first_flagged(client, DEMO)
    client.post(f"/api/{DEMO}/decisions", json={"sample_id": sid, "decision": "accept_suggestion"})
    body = {"policy": "reviewed_plus_auto_flag", "drop_exact_duplicates": True, "drop_test_leakage": True}
    preview = client.post(f"/api/{DEMO}/export/preview", json=body).json()
    out = client.post(f"/api/{DEMO}/export", json=body).json()
    for key in ("rows_in_run", "rows_exported", "rows_dropped", "rows_changed", "changed_by_source"):
        assert preview[key] == out["summary"][key], key
    names = {f["name"] for f in out["files"]}
    assert {"corrected.csv", "changes_only.csv", "dropped_rows.csv", "audit_log.json", "report.html"} <= names
    csv = client.get(f"/api/{DEMO}/files/corrected.csv")
    assert csv.status_code == 200 and csv.text.startswith("sample_id,")
    log = client.get(f"/api/{DEMO}/export/audit-log").json()
    assert log["policy"] == "reviewed_plus_auto_flag"
    pq = client.get(f"/api/{DEMO}/export", params={"format": "parquet"})
    assert pq.status_code == 200 and pq.content[:4] == b"PAR1"
    assert client.get(f"/api/{DEMO}/export", params={"format": "csv"}).text.startswith("sample_id,")
    assert client.get(f"/api/{DEMO}/export", params={"format": "xml"}).status_code == 422


def test_report_in_real_use_view_hides_truth_file(client):
    r = client.post(f"/api/{DEMO}/report", headers=REAL_USE_HEADERS).json()
    assert r["real_use_view"] and r["html_url"].endswith("report_real_use.html")
    page = client.get(r["html_url"], headers=REAL_USE_HEADERS)
    assert page.status_code == 200
    assert "True label" not in page.text and "(ground truth)" not in page.text and "Real-Use mode" in page.text
    assert client.get(f"/api/{DEMO}/files/report.html", headers=REAL_USE_HEADERS).status_code == 403
    names = {f["name"] for f in client.get(f"/api/{DEMO}/files", headers=REAL_USE_HEADERS).json()}
    assert "report.html" not in names and "budget_curve.json" not in names
    assert client.get(f"/api/{DEMO}/files/report.html").status_code == 200


# ---------------------------------------------------------------------------
# intake: upload -> validate -> audit job -> results
# ---------------------------------------------------------------------------


def test_upload_validate_audit_flow(client):
    with open(FIXTURE_INPUTS / "messy.csv", "rb") as fh:
        up = client.post("/api/datasets/upload", files={"file": ("messy.csv", fh, "text/csv")})
    assert up.status_code == 200, up.text
    u = up.json()
    assert u["n_rows"] > 0 and u["suggestion"]["text_col"] and u["preview"]["rows"]
    assert client.get(f"/api/datasets/{u['dataset_id']}").json()["dataset_id"] == u["dataset_id"]
    v = client.post(f"/api/datasets/{u['dataset_id']}/validate", json={}).json()
    assert v["can_audit"] and v["llm"]["provider"] == "mock" and not v["llm"]["live"] and v["run_id"]
    job = client.post("/api/audits", json={"dataset_id": u["dataset_id"]}).json()
    assert job["job_id"] == v["run_id"]
    state = _wait(client, job["job_id"])
    assert state["status"] == "complete", state
    assert "budget" in state["stages"] and state["fraction"] == 1.0
    events = client.get(f"/api/audits/{job['job_id']}/events").text
    assert "event: done" in events
    summary = client.get(f"/api/{job['job_id']}/summary").json()
    assert summary["mode"] == "real-use" and summary["file_name"] == "messy.csv"
    assert job["job_id"] in {s["ds"] for s in client.get("/api/sessions").json()["items"]}
    again = client.post("/api/audits", json={"dataset_id": u["dataset_id"]}).json()
    again = _wait(client, again["job_id"])
    assert again["reused"] is True


def test_hygiene_only_upload(client):
    with open(FIXTURE_INPUTS / "unlabelled.csv", "rb") as fh:
        u = client.post("/api/datasets/upload", files={"file": ("unlabelled.csv", fh, "text/csv")}).json()
    v = client.post(f"/api/datasets/{u['dataset_id']}/validate", json={}).json()
    assert not v["can_audit"] and v["hygiene_only_available"]
    assert client.post("/api/audits", json={"dataset_id": u["dataset_id"]}).status_code == 422
    job = client.post("/api/audits", json={"dataset_id": u["dataset_id"], "hygiene_only": True}).json()
    state = _wait(client, job["job_id"])
    assert state["status"] == "complete", state
    ds = job["job_id"]
    assert client.get(f"/api/{ds}/hygiene/summary").json()["labelled"] is False
    assert client.get(f"/api/{ds}/queue").status_code == 409


def test_live_provider_audit_needs_key(client):
    with open(FIXTURE_INPUTS / "clean.csv", "rb") as fh:
        u = client.post("/api/datasets/upload", files={"file": ("clean.csv", fh, "text/csv")}).json()
    r = client.post("/api/audits", json={"dataset_id": u["dataset_id"], "settings": {"llm_provider": "groq"}, "confirm_live": True})
    assert r.status_code == 422 and "GROQ_API_KEY" in r.json()["detail"]


def test_upload_rejects_empty_file(client):
    r = client.post("/api/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# research results
# ---------------------------------------------------------------------------


def test_research_results_unavailable_without_reports(client):
    o = client.get("/api/benchmark/overview").json()
    assert o["available"] is False and "not available yet" in o["reason"]


def test_research_results_from_reports_dir(reports_client):
    c = reports_client
    o = c.get("/api/benchmark/overview").json()
    assert o["available"] and o["seeds"] == [42, 43] and o["n_cells"] == 2 and o["figures"] == ["detection_auroc.png"]
    r = c.get("/api/benchmark/results", params={"method": "v1"}).json()
    assert r["total"] == 1 and r["items"][0]["auroc"] == 0.8
    ne = c.get("/api/benchmark/noise-estimation").json()
    assert ne["total"] == 2 and {"eta_hat", "eta_true"} <= set(ne["columns"])
    assert c.get("/api/benchmark/significance").json()["available"]
    assert not c.get("/api/benchmark/llm-routing").json()["available"]
    assert not c.get("/api/benchmark/llm-eval").json()["available"]
    assert c.get("/api/benchmark/figures/detection_auroc.png").status_code == 200
    assert c.get("/api/benchmark/figures/..%2Fmethod_results.csv").status_code == 404
    # Research results carry ground-truth metrics: never in Real-Use view.
    ro = c.get("/api/benchmark/overview", headers=REAL_USE_HEADERS).json()
    assert ro["available"] is False and "Benchmark mode" in ro["reason"]
    assert c.get("/api/benchmark/results", headers=REAL_USE_HEADERS).json()["items"] == []


# ---------------------------------------------------------------------------
# OpenAPI contract for the frontend
# ---------------------------------------------------------------------------


def test_openapi_snapshot_is_current(client):
    """frontend/openapi.json is the source of frontend/src/api/types.ts; regenerate with scripts/dump_openapi.py."""
    snapshot = ROOT / "frontend" / "openapi.json"
    assert snapshot.exists(), "run: python scripts/dump_openapi.py"
    committed = json.loads(snapshot.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(client.app.openapi())), "OpenAPI changed: run python scripts/dump_openapi.py"


# ---------------------------------------------------------------------------
# service side of P6a: budget curve precomputed at audit time; `datadoctor serve`
# ---------------------------------------------------------------------------


def test_audit_writes_budget_curve_without_oracle_in_real_use(built):
    curve = json.loads((built["real_dir"] / "budget_curve.json").read_text(encoding="utf-8"))
    run = json.loads((built["real_dir"] / "run.json").read_text(encoding="utf-8"))
    assert "budget" in run["timings_s"]
    if curve["available"]:
        assert set(curve["curves"]) == {"accept_suggestions"}
        assert curve["evaluation"] in ("test_split", "holdout_from_your_labels")
        assert [p["fraction"] for p in curve["curves"]["accept_suggestions"]] == list(service.BUDGET_FRACTIONS)
    demo = json.loads((built["demo_dir"] / DEMO / "budget_curve.json").read_text(encoding="utf-8"))
    assert demo["available"] and set(demo["curves"]) == {"accept_suggestions", "oracle_fix"} and demo["evaluation"] == "test_split"


def test_scores_have_p_given_label(built):
    import pandas as pd

    s = pd.read_parquet(built["real_dir"] / "scores.parquet")
    scored = s[s["scored"]]
    assert scored["p_given_label"].between(0, 1).all() and s.loc[~s["scored"], "p_given_label"].isna().all()


def test_serve_command_builds_app_and_runs_uvicorn(built, monkeypatch, tmp_path):
    import uvicorn
    from typer.testing import CliRunner

    from datadoctor.cli import app as cli

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda application, host, port, log_level: seen.update(app=application, host=host, port=port))
    result = CliRunner().invoke(cli, ["serve", "--run", str(built["real_dir"]), "--port", "8765", "--no-browser",
                                      "--runs-dir", str(tmp_path / "runs"), "--demo-dir", str(built["demo_dir"])])
    assert result.exit_code == 0, result.output
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8765
    with TestClient(seen["app"]) as c:
        assert c.get("/api/config").json()["default_ds"] == built["real_ds"]
    bad = CliRunner().invoke(cli, ["serve", "--run", str(tmp_path / "missing"), "--no-browser"])
    assert bad.exit_code == 1
