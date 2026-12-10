"""Intake robustness: every fixture under tests/fixtures/intake is detected, validated and, when auditable,
audited and exported end to end (offline: stand-in embedder, mock LLM). Files that cannot be audited get a
plain explanation with a stable code, never an error."""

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

from datadoctor.api.app import create_app  # noqa: E402
from datadoctor.api.core import is_forbidden_key  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "intake"

# name -> (text_col, label_col, can_audit, blocking_code)
EXPECTED = {
    "comma_utf8.csv": ("text", "label", True, None),
    "semicolon.csv": ("text", "label", True, None),
    "latin1.csv": ("text", "label", True, None),
    "cp1252.csv": ("text", "label", True, None),
    "utf8_bom.csv": ("text", "label", True, None),
    "quoted_multiline.csv": ("text", "label", True, None),
    "no_header.csv": ("col_0", "col_1", True, None),
    "label_first.csv": ("text", "label", True, None),
    "numeric_labels.csv": ("text", "label", True, None),
    "extra_id_date.csv": ("text", "label", True, None),
    "label_variants.csv": ("text", "label", True, None),
    "blank_labels.csv": ("text", "label", True, None),
    "tiny_class.csv": ("text", "label", True, None),
    "excel.xlsx": ("text", "label", True, None),
    "records.jsonl": ("text", "label", True, None),
    "mixed_text_tabular.csv": ("text", "label", True, None),
    "tabular_iris.csv": (None, "species", True, None),
    "tabular_wine.csv": (None, "class", True, None),
    "single_class.csv": ("text", "label", False, "single_class"),
    "continuous_target.csv": ("text", None, False, "continuous_target"),
    "text_only.csv": ("text", None, False, "no_label"),
    "image_paths.csv": (None, "label", False, "image_paths"),
    "district_land_metrics.csv": (None, None, False, "no_label"),
}


def _wait(client: TestClient, job_id: str, timeout: float = 240.0) -> dict:
    deadline = time.time() + timeout
    state: dict = {}
    while time.time() < deadline:
        state = client.get(f"/api/audits/{job_id}").json()
        if state["status"] in ("complete", "failed", "cancelled", "interrupted"):
            return state
        time.sleep(0.05)
    raise AssertionError(f"audit did not finish: {state}")


def _forbidden_keys(value, path="") -> list:
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if is_forbidden_key(k):
                found.append(f"{path}/{k}")
            found += _forbidden_keys(v, f"{path}/{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value[:50]):
            found += _forbidden_keys(v, f"{path}[{i}]")
    return found


@pytest.fixture
def client(tmp_path, fake_extractor):
    app = create_app(runs_dir=tmp_path / "runs", demo_dir=tmp_path / "no_demo", reports_dir=tmp_path / "no_reports",
                     cache_dir=tmp_path / "cache", llm_cache_path=tmp_path / "llm.db", sse_poll_s=0.05)
    with TestClient(app) as c:
        yield c


def _upload(client: TestClient, name: str) -> dict:
    source = FIXTURES / name
    up = client.post("/api/datasets/upload", files={"file": (name, source.read_bytes(), "application/octet-stream")})
    assert up.status_code == 200, up.text
    return up.json()


def test_fixture_table_covers_every_fixture_file():
    on_disk = {p.name for p in FIXTURES.iterdir() if p.name != "README.txt"}
    assert on_disk == set(EXPECTED), on_disk ^ set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_detection_and_validation(name, client):
    text_col, label_col, can_audit, code = EXPECTED[name]
    upload = _upload(client, name)
    sug = upload["suggestion"]
    assert sug["text_col"] == text_col, sug
    assert sug["label_col"] == label_col, sug
    r = client.post(f"/api/datasets/{upload['dataset_id']}/validate", json={})
    assert r.status_code == 200, r.text  # never an error, even when the file cannot be audited
    v = r.json()
    assert v["can_audit"] is can_audit, v
    assert v["validation"]["blocking_code"] == code, v["validation"]
    if can_audit:
        assert v["blocking_reason"] is None and v["validation"]["n_classes"] >= 2
    else:
        assert len(v["blocking_reason"]) > 40  # a real explanation
        assert v["run_id"] is None


def test_id_date_and_url_columns_are_never_the_label_or_text(client):
    sug = _upload(client, "extra_id_date.csv")["suggestion"]
    assert sug["id_col"] == "review_id"
    assert sug["label_col"] == "label" and sug["text_col"] == "text"
    assert sug["kinds"]["created_at"] == "date" and sug["kinds"]["source_url"] == "url"
    assert {"created_at", "source_url"} <= set(sug["excluded_columns"])


def test_district_file_is_profiled_not_audited(client):
    sug = _upload(client, "district_land_metrics.csv")["suggestion"]
    assert sug["kinds"]["year"] == "constant" and sug["kinds"]["district_id"] == "id"
    assert sug["mode"] == "none" and sug["id_col"] == "district_id"
    v = client.post("/api/datasets/" + _upload(client, "district_land_metrics.csv")["dataset_id"] + "/validate", json={}).json()
    assert v["validation"]["quality_scan_available"] is True


def test_label_variants_are_merged_shown_and_undoable(client):
    ds = _upload(client, "label_variants.csv")["dataset_id"]
    merged = client.post(f"/api/datasets/{ds}/validate", json={}).json()["validation"]
    assert merged["n_classes"] == 3 and merged["label_variants_merged"] is True
    assert sorted(v["canonical"] for v in merged["label_variants"]) == ["Finance", "Health", "Sport"]
    first = merged["label_variants"][0]
    assert len(first["variants"]) == 2 and all(set(x) == {"value", "count"} for x in first["variants"])
    undone = client.post(f"/api/datasets/{ds}/validate", json={"mapping": {"merge_label_variants": False}}).json()
    assert undone["validation"]["n_classes"] == 6 and undone["validation"]["label_variants_merged"] is False
    assert undone["mapping"]["merge_label_variants"] is False and undone["run_id"] != client.post(
        f"/api/datasets/{ds}/validate", json={}).json()["run_id"]


def test_blank_labels_and_empty_text_are_excluded_and_counted(client):
    v = client.post(f"/api/datasets/{_upload(client, 'blank_labels.csv')['dataset_id']}/validate", json={}).json()["validation"]
    assert v["dropped_missing_label"] > 0 and v["dropped_empty_text"] == 1
    assert v["rows_kept"] == v["rows_read"] - v["dropped_missing_label"] - v["dropped_empty_text"]


def test_tiny_class_is_excluded_from_scoring_with_a_message(client):
    v = client.post(f"/api/datasets/{_upload(client, 'tiny_class.csv')['dataset_id']}/validate", json={}).json()["validation"]
    assert v["rare_classes"] == {"rare": 1}
    assert any("excluded from scoring" in w for w in v["warnings"])


def test_manual_choice_overrides_detection(client):
    ds = _upload(client, "mixed_text_tabular.csv")["dataset_id"]
    v = client.post(f"/api/datasets/{ds}/validate", json={"mapping": {"label_col": "region"}}).json()
    assert v["mapping"]["label_col"] == "region" and v["validation"]["class_counts"].keys() >= {"north"}


def test_continuous_column_chosen_as_label_is_refused_with_a_reason(client):
    ds = _upload(client, "continuous_target.csv")["dataset_id"]
    v = client.post(f"/api/datasets/{ds}/validate", json={"mapping": {"label_col": "price"}}).json()
    assert v["can_audit"] is False and v["validation"]["blocking_code"] == "continuous_target"
    assert "continuous" in v["blocking_reason"]


def test_multiple_text_columns_are_joined_and_recorded(client):
    csv = "title,body,label\n" + "\n".join(
        f"Headline number {i} about topic {i % 3},Body text of article {i} discussing the topic in some detail here.,{'abc'[i % 3]}"
        for i in range(60)
    )
    up = client.post("/api/datasets/upload", files={"file": ("two_text.csv", csv.encode(), "text/csv")}).json()
    body = {"mapping": {"text_join": ["title", "body"]}}
    v = client.post(f"/api/datasets/{up['dataset_id']}/validate", json=body).json()
    assert v["can_audit"] and v["validation"]["text_columns"] == ["title", "body"]
    assert v["mapping"]["text_join"] == ["title", "body"]


def test_hygiene_only_for_a_text_file_without_labels(client):
    ds = _upload(client, "text_only.csv")["dataset_id"]
    v = client.post(f"/api/datasets/{ds}/validate", json={}).json()
    assert v["hygiene_only_available"] is True
    job = client.post("/api/audits", json={"dataset_id": ds, "hygiene_only": True}).json()
    assert _wait(client, job["job_id"])["status"] == "complete"


@pytest.mark.parametrize("name", sorted(n for n, e in EXPECTED.items() if e[2]))
def test_auditable_fixture_full_audit_and_export(name, client):
    source = FIXTURES / name
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    upload = _upload(client, name)
    job = client.post("/api/audits", json={"dataset_id": upload["dataset_id"]}).json()
    state = _wait(client, job["job_id"])
    assert state["status"] == "complete", state
    ds = job["job_id"]
    summary = client.get(f"/api/{ds}/summary").json()
    assert summary["n_rows"] >= 20 and summary["mode"] == "real-use"
    queue = client.get(f"/api/{ds}/queue", params={"page_size": 5}).json()
    sample = client.get(f"/api/{ds}/samples/{queue['items'][0]['sample_id']}").json() if queue["items"] else {}
    preview = client.post(f"/api/{ds}/export/preview", json={"policy": "reviewed_only"}).json()
    out = client.post(f"/api/{ds}/export", json={"policy": "reviewed_only"}).json()
    corrected = pd.read_csv(io.StringIO(client.get(f"/api/{ds}/files/corrected.csv").text))
    assert len(corrected) == out["summary"]["rows_exported"] > 0
    # Real-Use: no ground truth anywhere a user can see it
    assert _forbidden_keys(summary) == [] and _forbidden_keys(queue) == []
    assert _forbidden_keys(sample) == [] and _forbidden_keys(preview) == []
    assert not [c for c in corrected.columns if is_forbidden_key(c)], list(corrected.columns)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_tabular_run_is_labelled_and_uses_two_different_representations(client, tmp_path):
    upload = _upload(client, "tabular_iris.csv")
    assert upload["suggestion"]["mode"] == "tabular"
    job = client.post("/api/audits", json={"dataset_id": upload["dataset_id"]}).json()
    assert _wait(client, job["job_id"])["status"] == "complete"
    ds = job["job_id"]
    summary = client.get(f"/api/{ds}/summary").json()
    assert summary["input_mode"] == "tabular"
    sample = client.get(f"/api/{ds}/samples/{client.get(f'/api/{ds}/queue', params={'page_size': 1}).json()['items'][0]['sample_id']}").json()
    assert "sepal_length:" in sample["text"] and "\n" in sample["text"]  # the row as "col: value" lines
    run = client.get(f"/api/{ds}/run").json() if client.get(f"/api/{ds}/run").status_code == 200 else {}
    rep = (run.get("representation") or summary.get("representation") or {})
    assert rep.get("dim_a") and rep.get("dim_b") and rep["numeric_cols"] == ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def test_mixed_text_and_tabular_mode_runs(client):
    ds = _upload(client, "mixed_text_tabular.csv")["dataset_id"]
    body = {"dataset_id": ds, "mapping": {"mode": "text_tabular"}}
    v = client.post(f"/api/datasets/{ds}/validate", json={"mapping": {"mode": "text_tabular"}}).json()
    assert v["can_audit"] and v["validation"]["mode"] == "text_tabular"
    assert sorted(v["validation"]["feature_cols"]) == ["price", "region"]
    job = client.post("/api/audits", json=body).json()
    assert _wait(client, job["job_id"])["status"] == "complete"
    assert client.get(f"/api/{job['job_id']}/summary").json()["input_mode"] == "text_tabular"


def test_old_text_mappings_keep_their_run_ids():
    from datadoctor import service

    m = service.ColumnMapping(text_col="text", label_col="label")
    base = service.compute_run_id("abc", m, service.AuditSettings())
    import json
    from dataclasses import asdict

    legacy = {k: v for k, v in asdict(m).items() if k not in ("mode", "feature_cols", "merge_label_variants")}
    assert service._mapping_for_hash(m) == legacy  # run ids of existing text audits do not change
    assert service.compute_run_id("abc", service.ColumnMapping(text_col="text", label_col="label", mode="tabular"), service.AuditSettings()) != base
    assert service.compute_run_id("abc", service.ColumnMapping(text_col="text", label_col="label", merge_label_variants=False), service.AuditSettings()) != base


def test_tabular_backbones_are_genuinely_different_views():
    import numpy as np

    from datadoctor import tabular

    df = pd.read_csv(FIXTURES / "tabular_wine.csv")
    feats = tabular.build_features(df, [c for c in df.columns if c != "class"], seed=1)
    a, b = feats.matrix_a, feats.matrix_b
    assert a.shape[0] == b.shape[0] == len(df) and np.isfinite(a).all() and np.isfinite(b).all()
    # B is a quantile transform + PCA: its columns are uncorrelated, A's are not
    def off(m):
        k = min(m.shape[1], 6)
        return np.abs(np.corrcoef(m[:, :k].T) - np.eye(k)).max()

    assert off(b) < 1e-3 < off(a)
    assert np.linalg.matrix_rank(b) == b.shape[1]  # no empty components
    assert feats.dropped == {} or all(isinstance(v, str) for v in feats.dropped.values())


def test_high_cardinality_and_constant_columns_are_dropped_with_a_note():
    from datadoctor import tabular

    n = 80
    df = pd.DataFrame({"x": range(n), "const": 1, "code": [f"c{i}" for i in range(n)], "grp": ["a", "b"] * (n // 2)})
    feats = tabular.build_features(df, ["x", "const", "code", "grp"])
    assert set(feats.dropped) == {"const", "code"}
    assert any("code" in note and "categories" in note for note in feats.notes)
    assert feats.numeric_cols == ["x"] and feats.categorical_cols == ["grp"]
    rows = tabular.serialise_rows(df.assign(long=["y" * 500] * n), ["x", "long"])
    assert rows.iloc[0].startswith("x: 0\nlong: ") and len(rows.iloc[0]) < 120


def test_quality_scan_endpoint_for_a_file_without_a_label(client):
    source = FIXTURES / "district_land_metrics.csv"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    ds = _upload(client, "district_land_metrics.csv")["dataset_id"]
    r = client.post(f"/api/datasets/{ds}/quality-scan")
    assert r.status_code == 200, r.text
    out = r.json()
    assert "not label-error detection" in out["disclaimer"]
    assert out["summary"]["constant_columns"] == ["year"] and out["summary"]["id_columns"] == ["district_id"]
    assert out["summary"]["sign_anomaly_rows"] == 12 and out["summary"]["duplicates"] == 0
    assert any(f["id"] == "District_210" and f["column"] == "cropland_area_ha" for f in out["findings"])
    assert client.get(f"/api/datasets/{ds}/quality-scan").json()["n_rows"] == 500
    csv = client.get(out["annotated_url"])
    assert csv.status_code == 200 and "dq_reasons" in csv.text.splitlines()[0]
    page = client.get(out["report_url"])
    assert page.status_code == 200 and "not label-error detection" in page.text
    assert client.get(f"/api/datasets/{ds}/quality-scan/secret.txt").status_code == 404
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert _forbidden_keys(out) == []
