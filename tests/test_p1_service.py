"""P1: service layer and run directory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datadoctor import service
from datadoctor.service import AuditError, AuditSettings, ColumnMapping

CLASSES = ["sports", "business", "science"]
RUN_FILES = ("run.json", "input_preview.csv", "scores.parquet", "neighbours.parquet", "coords.parquet", "hygiene.csv", "review.sqlite")


def _fake_vector(text: str, dim: int = 16) -> np.ndarray:
    """Deterministic per-text embedding clustered by the class word in the text."""
    centres = np.random.default_rng(0).standard_normal((len(CLASSES), dim))
    word = next((i for i, c in enumerate(CLASSES) if c in text), 0)
    rng = np.random.default_rng(int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16))
    v = centres[word] + 0.6 * rng.standard_normal(dim)
    return v / np.linalg.norm(v)


class CountingExtractor:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, texts, backbone_id, *, fit_mask, model_revision):
        self.calls.append(backbone_id)
        offset = 0.0 if backbone_id.endswith("a") or backbone_id == "minilm_l6" else 0.05
        return np.stack([_fake_vector(t) + offset for t in texts]).astype(np.float32)


@pytest.fixture
def extractor(monkeypatch) -> CountingExtractor:
    fake = CountingExtractor()
    monkeypatch.setattr(service, "_extract", fake)
    return fake


@pytest.fixture
def dirs(tmp_path):
    return {"runs_dir": tmp_path / "runs", "cache_dir": tmp_path / "cache", "llm_cache_path": tmp_path / "llm.db"}


def _write_csv(path: Path, n: int = 150, noise: float = 0.12, with_split: bool = False, with_truth: bool = False) -> Path:
    rng = np.random.default_rng(1)
    true = np.arange(n) % len(CLASSES)
    given = true.copy()
    flip = rng.random(n) < noise
    given[flip] = (given[flip] + 1) % len(CLASSES)
    df = pd.DataFrame(
        {
            "doc_id": [f"d{i:04d}" for i in range(n)],
            "text": [f"{CLASSES[t]} story number {i} about {CLASSES[t]} things" for i, t in enumerate(true)],
            "label": [CLASSES[g] for g in given],
        }
    )
    if with_truth:
        df["clean"] = [CLASSES[t] for t in true]
    if with_split:
        df["split"] = np.where(np.arange(n) % 5 == 0, "test", "train")
        df.loc[df["split"] == "test", "label"] = [CLASSES[t] for t in true[df["split"] == "test"]]
    df.to_csv(path, index=False)
    return path


def test_audit_writes_every_run_file(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv")
    result = service.run_audit(csv, ColumnMapping(id_col="doc_id"), AuditSettings(), **dirs)

    assert not result.reused
    assert result.run_dir == dirs["runs_dir"] / result.run_id
    for name in RUN_FILES:
        assert (result.run_dir / name).exists(), name
    assert (result.run_dir / "exports").is_dir()
    assert not list(dirs["runs_dir"].glob(".staging-*"))
    assert ":" not in result.run_id and len(result.run_id) == 12

    run = json.loads((result.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "complete" and run["mode"] == "real-use"
    assert run["input"]["file_name"] == "data.csv"
    assert run["input"]["sha256"] == service.sha256_file(csv)
    assert run["column_mapping"]["text_col"] == "text"
    assert run["backbones"] == {"A": "minilm_l6", "B": "bge_small"}
    assert set(run["timings_s"]) >= set(service.STAGES) - {"parse"} | {"total"}
    assert 0.0 <= run["estimated_noise_rate"] <= 1.0
    assert "datadoctor" in run["versions"]

    data = service.load_run(result.run_dir)
    scores = data.scores
    assert len(scores) == 150 and scores["sample_id"].is_unique
    assert {"true_label", "is_noisy"}.isdisjoint(scores.columns)
    assert set(scores["given_label_name"]) == set(CLASSES)
    assert set(scores["route_bucket"]) <= {"auto_flag", "llm_judge", "human_queue", "auto_clear"}
    assert scores["source_id"].tolist() == [f"d{i:04d}" for i in range(150)]
    assert sorted(scores["fused_rank"].astype(int)) == list(range(1, 151))
    assert sum(run["bucket_counts"].values()) == 150

    # Neighbours come from the V2 k-NN index: at most 5 per sample, never the sample itself.
    nb = data.neighbours
    assert nb.groupby("sample_id").size().max() <= 5
    assert (nb["sample_id"] != nb["neighbour_id"]).all()
    assert set(nb["neighbour_label_name"]) <= set(CLASSES)
    assert len(data.coords) == 150 and np.isfinite(data.coords[["x", "y"]].to_numpy()).all()


def test_identical_audit_reuses_run_and_makes_zero_extractor_calls(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv")
    first = service.run_audit(csv, ColumnMapping(), AuditSettings(), **dirs)
    assert extractor.calls == ["minilm_l6", "bge_small"]

    extractor.calls.clear()
    second = service.run_audit(csv, ColumnMapping(), AuditSettings(), **dirs)
    assert extractor.calls == []
    assert second.reused and second.run_id == first.run_id


def test_changed_settings_make_a_new_run_from_the_embedding_cache(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv")
    first = service.run_audit(csv, ColumnMapping(), AuditSettings(), **dirs)
    extractor.calls.clear()

    second = service.run_audit(csv, ColumnMapping(), AuditSettings(delta_gap=0.25), **dirs)
    assert extractor.calls == []
    assert second.run_id != first.run_id and not second.reused
    assert second.run["cache_stats"] == {"minilm_l6": {"hits": 1, "misses": 0}, "bge_small": {"hits": 1, "misses": 0}}
    # Same embeddings, so the detector views (independent of routing settings) are identical.
    a, b = service.load_run(first.run_dir).scores, service.load_run(second.run_dir).scores
    pd.testing.assert_series_equal(a["fused_score"], b["fused_score"])


def test_cache_is_keyed_by_content_not_file_name(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv")
    copy = tmp_path / "renamed.csv"
    copy.write_bytes(csv.read_bytes())
    service.run_audit(csv, ColumnMapping(), AuditSettings(), **dirs)
    extractor.calls.clear()
    service.run_audit(copy, ColumnMapping(), AuditSettings(seed=7), **dirs)
    assert extractor.calls == []


def test_progress_callback_reports_every_stage_in_order(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv")
    events = []
    service.run_audit(csv, ColumnMapping(), AuditSettings(), progress_cb=lambda s, f, m: events.append((s, f, m)), **dirs)
    stages = list(dict.fromkeys(stage for stage, _, _ in events))
    assert stages == list(service.STAGES)
    fractions = [f for _, f, _ in events]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0 and all(0.0 <= f <= 1.0 for f in fractions)


def test_split_column_keeps_test_rows_out_of_scoring(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv", with_split=True)
    result = service.run_audit(csv, ColumnMapping(split_col="split"), AuditSettings(), **dirs)
    data = service.load_run(result.run_dir)
    test_rows = data.scores[data.scores["split"] == "test"]
    assert len(test_rows) == 30
    assert (test_rows["route_bucket"] == service.TEST_SPLIT_BUCKET).all() and not test_rows["scored"].any()
    assert test_rows["fused_score"].isna().all()
    test_ids = set(test_rows["sample_id"])
    assert test_ids.isdisjoint(data.neighbours["sample_id"]) and test_ids.isdisjoint(data.neighbours["neighbour_id"])
    assert test_ids.isdisjoint(data.coords["sample_id"])
    assert result.run["n_train"] == 120 and result.run["n_test"] == 30


def test_real_use_never_stores_clean_labels_but_benchmark_does(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv", with_truth=True)
    mapping = ColumnMapping(true_label_col="clean")
    real = service.run_audit(csv, mapping, AuditSettings(mode="real-use"), **dirs)
    bench = service.run_audit(csv, mapping, AuditSettings(mode="benchmark"), **dirs)
    real_scores = service.load_run(real.run_dir).scores
    bench_scores = service.load_run(bench.run_dir).scores
    assert {"true_label", "true_label_name", "is_noisy"}.isdisjoint(real_scores.columns)
    assert not real.run["has_ground_truth"]
    assert bench.run["has_ground_truth"]
    assert bench_scores["is_noisy"].sum() == (bench_scores["given_label"] != bench_scores["true_label"]).sum() > 0


def test_mock_llm_rows_are_labelled_mock(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv", n=300, noise=0.2)
    result = service.run_audit(csv, ColumnMapping(), AuditSettings(llm_provider="mock"), **dirs)
    scores = service.load_run(result.run_dir).scores
    judged = scores["route_bucket"] == "llm_judge"
    assert set(scores.loc[judged, "llm_source"]) <= {"mock"}
    assert (scores.loc[~judged, "llm_source"] == "none").all()
    assert (scores.loc[~judged, "llm_rationale"] == "").all()
    assert result.run["llm_judge"]["usage"]["calls"] + result.run["llm_judge"]["usage"]["cache_hits"] == int(judged.sum())
    assert set(scores["suggestion_source"]) <= {"llm", "probe"}

    none_run = service.run_audit(csv, ColumnMapping(), AuditSettings(llm_provider="none"), **dirs)
    assert (service.load_run(none_run.run_dir).scores["llm_source"] == "none").all()


def test_live_llm_needs_explicit_confirmation(tmp_path, extractor, dirs, monkeypatch):
    # A configured provider (fake key, SDK present) still needs explicit confirmation.
    # Without a key, P5 stops earlier with the key explanation (tests/test_p5_llm.py).
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-a-real-secret")
    monkeypatch.setattr(service, "_sdk_installed", lambda module: True)
    csv = _write_csv(tmp_path / "data.csv")
    with pytest.raises(AuditError, match="confirm"):
        service.run_audit(csv, ColumnMapping(), AuditSettings(llm_provider="groq"), **dirs)
    assert not any(dirs["runs_dir"].iterdir()) if dirs["runs_dir"].exists() else True


def test_failed_audit_leaves_no_partial_run_directory(tmp_path, monkeypatch, dirs):
    def boom(*args, **kwargs):
        raise RuntimeError("extraction failed")

    monkeypatch.setattr(service, "_extract", boom)
    csv = _write_csv(tmp_path / "data.csv")
    with pytest.raises(RuntimeError):
        service.run_audit(csv, ColumnMapping(), AuditSettings(), **dirs)
    assert list(dirs["runs_dir"].iterdir()) == []


def test_bad_column_mapping_is_a_clear_error(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv")
    with pytest.raises(AuditError, match="not in the file"):
        service.run_audit(csv, ColumnMapping(label_col="category"), AuditSettings(), **dirs)


def test_max_rows_is_explicit_and_stratified(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv", n=300)
    full = service.run_audit(csv, ColumnMapping(), AuditSettings(), **dirs)
    assert full.run["n_rows"] == 300  # no hidden subsample
    small = service.run_audit(csv, ColumnMapping(), AuditSettings(max_rows=90), **dirs)
    scores = service.load_run(small.run_dir).scores
    assert len(scores) <= 90
    assert scores["given_label_name"].value_counts().min() >= 20
    assert scores["source_row"].is_monotonic_increasing


def test_record_decision_appends_to_the_run_review_store(tmp_path, extractor, dirs):
    csv = _write_csv(tmp_path / "data.csv")
    result = service.run_audit(csv, ColumnMapping(), AuditSettings(), **dirs)
    scores = service.load_run(result.run_dir).scores
    sid = int(scores.sort_values("fused_rank").iloc[0]["sample_id"])
    first = service.record_decision(result.run_dir, sid, "accept_suggestion", reviewer="tester")
    second = service.record_decision(result.run_dir, sid, "confirm_original")
    assert second > first
    history = service.list_decisions(result.run_dir)
    latest = service.list_decisions(result.run_dir, latest_only=True)
    assert len(history) == 2 and len(latest) == 1 and latest[0]["decision"] == "confirm_original"
    row = scores.loc[scores["sample_id"] == sid].iloc[0]
    assert history[0]["final_label"] == int(row["suggested_label"])
    assert latest[0]["final_label"] == int(row["given_label"])
    # Originals are untouched.
    assert service.load_run(result.run_dir).scores.equals(scores)
    with pytest.raises(AuditError):
        service.record_decision(result.run_dir, 10_000, "confirm_original")
    with pytest.raises(AuditError):
        service.record_decision(result.run_dir, sid, "approve")


def test_hygiene_only_run_for_unlabelled_files(tmp_path, extractor, dirs):
    df = pd.DataFrame({"body": ["alpha sports text", "beta business text", "alpha sports text", "gamma science text"] * 3})
    df.loc[len(df)] = ["unique science line"]
    csv = tmp_path / "unlabelled.csv"
    df.to_csv(csv, index=False)
    result = service.run_hygiene_only(csv, "body", runs_dir=dirs["runs_dir"], cache_dir=dirs["cache_dir"])
    data = service.load_run(result.run_dir)
    assert data.run["kind"] == "hygiene_only" and data.scores is None
    assert (data.hygiene["issue"] == "exact_dup").any()
    assert "label_conflict" not in set(data.hygiene["issue"])
    with pytest.raises(AuditError, match="hygiene-only"):
        service.record_decision(result.run_dir, 0, "confirm_original")


def test_content_cache_path_matches_the_research_runner(tmp_path):
    """The service must find the research runner's cached embeddings (AG News demo reuse)."""
    from benchmarks.runner.providers import _content_cache_path
    from datadoctor.io.loaders import load_from_dataframe

    df = pd.DataFrame({"text": [f"{c} sample {i}" for i, c in enumerate(CLASSES * 4)], "label": CLASSES * 4})
    art = load_from_dataframe(df, "text", "label", dataset_name="ag_news")
    for backbone, scope in (("minilm_l6", None), ("tfidf_svd384", "fit=train")):
        ours = service.content_cache_path(art.sha1_hashes, backbone, tmp_path, "ag_news", fit_scope=scope)
        assert ours == _content_cache_path(art, backbone, tmp_path, fit_scope=scope)


def test_text_cache_metadata_refactor_preserves_extractor_sidecar(tmp_path):
    """Rule 6: extract_text_embeddings writes exactly the metadata it wrote before the refactor."""
    from datadoctor.extractors.text import extract_text_embeddings, text_cache_metadata

    texts = [f"{c} sample text number {i}" for i, c in enumerate(CLASSES * 5)]
    mask = np.arange(len(texts)) % 4 != 0
    cache = tmp_path / "emb.npy"
    extract_text_embeddings(texts, "tfidf_svd384", cache_path=cache, fit_mask=mask)
    sidecar = next(tmp_path.glob("*.npy.json"))
    written = json.loads(sidecar.read_text(encoding="utf-8"))
    legacy = {
        "format_version": 2,
        "content_sha1": hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest(),
        "backbone_id": "tfidf_svd384",
        "model_id": "tfidf_svd384",
        "model_revision": "main",
        "extractor_version": "2",
        "max_length": None,
        "fit_mask_sha1": hashlib.sha1(mask.tobytes()).hexdigest(),
    }
    assert written == legacy == text_cache_metadata(texts, "tfidf_svd384", fit_mask=mask)
    assert text_cache_metadata(texts, "minilm_l6")["max_length"] == 256
    assert text_cache_metadata(texts, "minilm_l6")["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_cli_audit_is_a_thin_wrapper(tmp_path, extractor, dirs):
    from typer.testing import CliRunner

    from datadoctor.cli import app

    csv = _write_csv(tmp_path / "data.csv")
    args = ["audit", str(csv), "--runs-dir", str(dirs["runs_dir"]), "--cache-dir", str(dirs["cache_dir"]), "--llm-provider", "none"]
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 0, out.output
    runs = [p for p in dirs["runs_dir"].iterdir() if p.is_dir()]
    assert len(runs) == 1 and service.run_is_complete(runs[0])

    again = CliRunner().invoke(app, args)
    assert again.exit_code == 0 and "reusing" in again.output
    bad = CliRunner().invoke(app, ["audit", str(csv), "--label-col", "nope", "--runs-dir", str(dirs["runs_dir"])])
    assert bad.exit_code == 1 and "Traceback" not in bad.output and "not in the file" in bad.output


def test_review_store_closes_its_sqlite_connections(tmp_path, monkeypatch):
    """Regression: open handles kept review.sqlite locked on Windows, so run dirs could not be moved."""
    import sqlite3

    from datadoctor.review import store as store_mod

    opened = []
    real_connect = sqlite3.connect

    class Tracked(sqlite3.Connection):
        closed = False

        def close(self):
            self.closed = True
            super().close()

    def tracking_connect(*args, **kwargs):
        conn = real_connect(*args, factory=Tracked, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(store_mod.sqlite3, "connect", tracking_connect)
    store = store_mod.ReviewStore(tmp_path / "review.sqlite")
    store.add(fingerprint="f", sample_id=1, sample_sha1="a" * 40, original_label=0, decision="confirm_original")
    assert len(store.decisions("f")) == 1
    assert opened and all(conn.closed for conn in opened)


def test_load_from_dataframe_without_split_column_keeps_train_rows():
    """Regression: the default 80/20 split used a <U4 array, truncating 'train' to 'trai'."""
    from datadoctor.io.loaders import load_from_dataframe

    df = pd.DataFrame({"text": [f"{c} sample {i}" for i, c in enumerate(CLASSES * 10)], "label": CLASSES * 10})
    art = load_from_dataframe(df, "text", "label")
    assert set(art.split.tolist()) == {"train", "test"}
    assert art.n_train == 24 and art.n_test == 6
