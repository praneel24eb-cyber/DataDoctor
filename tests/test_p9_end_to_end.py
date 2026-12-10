"""P9: one end-to-end pass through the product API: load -> audit -> 3 decisions -> export -> report.

Run on two P2 fixtures (a CSV and a fastText text file), offline, with the offline stand-in embedder and the mock LLM.
Every other fixture is covered by tests/test_p2_universal_input.py and tests/test_p3_robust_audit.py.
"""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import FIXTURE_INPUTS  # noqa: E402
from datadoctor.api.app import create_app  # noqa: E402


def _wait(client: TestClient, job_id: str, timeout: float = 180.0) -> dict:
    deadline = time.time() + timeout
    state: dict = {}
    while time.time() < deadline:
        state = client.get(f"/api/audits/{job_id}").json()
        if state["status"] in ("complete", "failed", "cancelled", "interrupted"):
            return state
        time.sleep(0.05)
    raise AssertionError(f"audit did not finish: {state}")


@pytest.mark.parametrize("fixture", ["clean.csv", "fasttext.txt"])
def test_load_audit_decide_export_report(fixture, tmp_path, fake_extractor):
    source = FIXTURE_INPUTS / fixture
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=tmp_path / "no_demo", reports_dir=tmp_path / "no_reports",
                     cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db", sse_poll_s=0.05)
    with TestClient(app) as client:
        # 1. load
        up = client.post("/api/datasets/upload", files={"file": (fixture, source.read_bytes(), "application/octet-stream")})
        assert up.status_code == 200, up.text
        upload = up.json()
        assert upload["n_rows"] > 20
        validation = client.post(f"/api/datasets/{upload['dataset_id']}/validate", json={}).json()
        assert validation["can_audit"], validation

        # 2. audit (live progress, mock LLM, offline)
        job = client.post("/api/audits", json={"dataset_id": upload["dataset_id"]}).json()
        state = _wait(client, job["job_id"])
        assert state["status"] == "complete", state
        ds = job["job_id"]
        summary = client.get(f"/api/{ds}/summary").json()
        assert summary["mode"] == "real-use" and summary["n_rows"] > 20

        # 3. three decisions on the top of the queue: accept, confirm, choose another label
        items = client.get(f"/api/{ds}/queue", params={"page_size": 3}).json()["items"]
        assert len(items) == 3
        first, second, third = items
        accept = "accept_suggestion" if first["suggested_label_name"] and first["suggested_label_name"] != first["given_label_name"] else "confirm_original"
        other = next(n for n in summary["class_names"] if n != third["given_label_name"])
        for item, body in (
            (first, {"decision": accept, "reviewer": "tester", "note": "end-to-end"}),
            (second, {"decision": "confirm_original"}),
            (third, {"decision": "custom_label", "final_label_name": other}),
        ):
            r = client.post(f"/api/{ds}/decisions", json={"sample_id": item["sample_id"], **body})
            assert r.status_code == 200, r.text
        history = client.get(f"/api/{ds}/decisions").json()
        assert history["total"] == 3
        decided = {i["sample_id"]: client.get(f"/api/{ds}/samples/{i['sample_id']}").json() for i in items}
        assert decided[third["sample_id"]]["final_label_name"] == other
        assert decided[second["sample_id"]]["final_label_name"] == second["given_label_name"]

        # 4. export: the corrected file reflects the three decisions, the original file is untouched
        body = {"policy": "reviewed_only"}
        preview = client.post(f"/api/{ds}/export/preview", json=body).json()
        out = client.post(f"/api/{ds}/export", json=body).json()
        assert preview["rows_exported"] == out["summary"]["rows_exported"] and preview["rows_changed"] == out["summary"]["rows_changed"]
        corrected = pd.read_csv(io.StringIO(client.get(f"/api/{ds}/files/corrected.csv").text))
        by_id = corrected.set_index("sample_id")
        for item in items:
            assert by_id.loc[item["sample_id"], "final_label"] == decided[item["sample_id"]]["final_label_name"]
        own_format = client.get(f"/api/{ds}/export", params={"format": "input"})
        assert own_format.status_code == 200 and own_format.text.strip()
        if fixture.endswith(".txt"):
            assert all(line.startswith("__label__") for line in own_format.text.splitlines() if line.strip())
        log = client.get(f"/api/{ds}/export/audit-log").json()
        assert log["policy"] == "reviewed_only"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before

        # 5. report: built, shared view has no ground truth (this is a Real-Use run)
        report = client.post(f"/api/{ds}/report").json()
        page = client.get(report["html_url"])
        assert page.status_code == 200 and "DataDoctor" in page.text
        assert "True label" not in page.text and "(ground truth)" not in page.text
        assert client.post(f"/api/{ds}/report", headers={"x-datadoctor-mode": "real-use"}).status_code == 200
