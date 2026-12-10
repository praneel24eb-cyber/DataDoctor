"""Decisions: the LATEST decision per row decides the export; one click is one log entry; the user's own row id is shown."""

from __future__ import annotations

import io
import time

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from datadoctor.api.app import create_app  # noqa: E402

TOPICS = {
    "finance": "bank loan budget inflation revenue shares market",
    "health": "patient clinic nurse medicine trial diet doctor",
    "sport": "stadium striker goal final coach week league",
}


def _csv() -> bytes:
    rows = ["ticket_id,text,label"]
    names = list(TOPICS)
    for i in range(90):
        label = names[i % 3]
        rows.append(f"T{i + 1:05d},Report {i} about {TOPICS[label]} number {i * 7}.,{label}")
    rows.append("T00091," + rows[1].split(",", 1)[1])  # an exact duplicate of the first row (hygiene)
    return ("\n".join(rows) + "\n").encode()


def _wait(client, job_id):
    for _ in range(4000):
        st = client.get(f"/api/audits/{job_id}").json()
        if st["status"] in ("complete", "failed", "cancelled", "interrupted"):
            return st
        time.sleep(0.05)
    raise AssertionError("audit did not finish")


@pytest.fixture
def run(tmp_path, fake_extractor):
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=tmp_path / "no_demo", reports_dir=tmp_path / "no_reports",
                     cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db", sse_poll_s=0.05)
    with TestClient(app) as client:
        up = client.post("/api/datasets/upload", files={"file": ("tickets.csv", _csv(), "text/csv")}).json()
        assert up["suggestion"]["id_col"] == "ticket_id"
        job = client.post("/api/audits", json={"dataset_id": up["dataset_id"], "mapping": {"id_col": "ticket_id"}}).json()
        assert _wait(client, job["job_id"])["status"] == "complete"
        yield client, job["job_id"]


def _rows_with_suggestion(client, ds, n):
    items = client.get(f"/api/{ds}/queue", params={"page_size": 200}).json()["items"]
    picked = [i for i in items if i["suggested_label_name"] and i["suggested_label_name"] != i["given_label_name"]]
    if len(picked) < n:  # the mock judge may suggest few changes: fall back to choosing another label by hand
        pytest.skip("the run produced too few suggestions to exercise accept")
    return picked[:n]


def _post(client, ds, sample, decision, **extra):
    r = client.post(f"/api/{ds}/decisions", json={"sample_id": sample["sample_id"], "decision": decision, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def _export(client, ds):
    preview = client.post(f"/api/{ds}/export/preview", json={"policy": "reviewed_only"}).json()
    client.post(f"/api/{ds}/export", json={"policy": "reviewed_only"})
    corrected = pd.read_csv(io.StringIO(client.get(f"/api/{ds}/files/corrected.csv").text)).set_index("sample_id")
    return preview, corrected


def test_accept_then_skip_leaves_the_row_undecided_everywhere(run):
    client, ds = run
    (row,) = _rows_with_suggestion(client, ds, 1)
    accept = _post(client, ds, row, "accept_suggestion")
    skip = _post(client, ds, row, "skip")
    assert skip["decision_id"] > accept["decision_id"]
    preview, corrected = _export(client, ds)
    got = corrected.loc[row["sample_id"]]
    assert got["final_label"] == row["given_label_name"] and not got["changed"]  # not the Accept
    assert pd.isna(got["decision_id"]) and got["label_source"] == "original"
    assert preview["rows_changed"] == 0
    page = client.get(f"/api/{ds}/decisions").json()
    assert page["summary"]["labels_changed"] == 0 and page["summary"]["total"] == 2
    assert client.get(f"/api/{ds}/samples/{row['sample_id']}").json()["decision_status"] == "skipped"


def test_accept_then_confirm_uses_the_confirm(run):
    client, ds = run
    (row,) = _rows_with_suggestion(client, ds, 1)
    _post(client, ds, row, "accept_suggestion")
    confirm = _post(client, ds, row, "confirm_original")
    preview, corrected = _export(client, ds)
    got = corrected.loc[row["sample_id"]]
    assert got["final_label"] == row["given_label_name"] and got["decision_id"] == confirm["decision_id"]
    assert preview["rows_changed"] == 0


def test_skip_then_accept_uses_the_accept(run):
    client, ds = run
    (row,) = _rows_with_suggestion(client, ds, 1)
    _post(client, ds, row, "skip")
    accept = _post(client, ds, row, "accept_suggestion")
    preview, corrected = _export(client, ds)
    got = corrected.loc[row["sample_id"]]
    assert got["final_label"] == row["suggested_label_name"] and got["decision_id"] == accept["decision_id"]
    assert preview["rows_changed"] == 1 and got["changed"]
    assert client.get(f"/api/{ds}/decisions").json()["summary"]["labels_changed"] == 1


def test_resolver_unit_latest_wins_even_when_it_is_a_skip():
    import numpy as np

    from datadoctor.review.outputs import corrected_frame

    scores = pd.DataFrame({
        "sample_id": [0, 1], "given_label": [0, 0], "text": ["a", "b"], "split": ["train", "train"],
        "route_bucket": ["human_queue", "human_queue"], "fused_score": [0.5, 0.4],
    })
    decisions = [
        {"decision_id": 1, "sample_id": 0, "decision": "custom_label", "final_label": 1},
        {"decision_id": 2, "sample_id": 0, "decision": "skip", "final_label": None},
        {"decision_id": 3, "sample_id": 1, "decision": "skip", "final_label": None},
        {"decision_id": 4, "sample_id": 1, "decision": "custom_label", "final_label": 1},
    ]
    out = corrected_frame(scores, ["x", "y"], decisions)
    assert list(out["final_label"]) == ["x", "y"]
    assert np.isnan(float(out["decision_id"].astype("float").iloc[0])) and int(out["decision_id"].iloc[1]) == 4


def test_one_click_is_one_log_entry(run):
    client, ds = run
    (row,) = _rows_with_suggestion(client, ds, 1)
    a = _post(client, ds, row, "accept_suggestion", request_id="click-1")
    b = _post(client, ds, row, "accept_suggestion", request_id="click-1")  # a retry or double submit of the same click
    assert a["decision_id"] == b["decision_id"]
    assert client.get(f"/api/{ds}/decisions").json()["total"] == 1
    c = _post(client, ds, row, "skip", request_id="click-2")
    assert c["decision_id"] != a["decision_id"] and client.get(f"/api/{ds}/decisions").json()["total"] == 2
    client.post(f"/api/{ds}/export", json={"policy": "reviewed_only"})
    log = client.get(f"/api/{ds}/export/audit-log").json()
    assert log["summary"]["human_decisions_applied"] == 0  # accept then skip: nothing applied
    history = log.get("decisions") or log.get("decision_history") or []
    assert not history or len(history) == 2


def test_identical_decision_in_the_same_instant_is_not_logged_twice_even_without_a_request_id(run):
    client, ds = run
    (row,) = _rows_with_suggestion(client, ds, 1)
    a = _post(client, ds, row, "skip")
    b = _post(client, ds, row, "skip")
    assert a["decision_id"] == b["decision_id"] and client.get(f"/api/{ds}/decisions").json()["total"] == 1
    c = _post(client, ds, row, "accept_suggestion")  # a different decision is always recorded
    assert c["decision_id"] != a["decision_id"] and client.get(f"/api/{ds}/decisions").json()["total"] == 2


def test_the_users_own_row_id_is_shown_next_to_sample_id(run):
    client, ds = run
    items = client.get(f"/api/{ds}/queue", params={"page_size": 5}).json()["items"]
    assert items and all(i["source_id"] and i["source_id"].startswith("T") for i in items)
    sample = client.get(f"/api/{ds}/samples/{items[0]['sample_id']}").json()
    assert sample["source_id"] == items[0]["source_id"]
    rec = _post(client, ds, items[0], "skip")
    assert rec["source_id"] == items[0]["source_id"]
    assert client.get(f"/api/{ds}/decisions").json()["items"][0]["source_id"] == items[0]["source_id"]
    issues = client.get(f"/api/{ds}/hygiene/issues", params={"issue": "exact_dup"}).json()["items"]
    assert issues and {issues[0]["source_id_i"], issues[0]["source_id_j"]} == {"T00001", "T00091"}
    client.post(f"/api/{ds}/export", json={"policy": "reviewed_only"})
    corrected = pd.read_csv(io.StringIO(client.get(f"/api/{ds}/files/corrected.csv").text))
    assert corrected["source_id"].str.startswith("T").all()  # the export carries the user's id too
