"""P3: robust audit on arbitrary data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import FIXTURE_INPUTS, HashExtractor
from datadoctor import service
from datadoctor.service import AuditSettings, ColumnMapping

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from make_input_fixtures import corpus  # noqa: E402

LABELLED_FIXTURES = sorted(
    p.name for p in FIXTURE_INPUTS.iterdir() if service.inspect_file(p).suggestion.label_col is not None
)


@pytest.fixture
def dirs(tmp_path):
    return {"runs_dir": tmp_path / "runs", "cache_dir": tmp_path / "cache", "llm_cache_path": tmp_path / "llm.db"}


def _csv(path: Path, texts, labels) -> Path:
    pd.DataFrame({"text": texts, "label": labels}).to_csv(path, index=False)
    return path


def test_labelled_fixture_list_is_complete():
    assert len(LABELLED_FIXTURES) == 16 and "unlabelled.csv" not in LABELLED_FIXTURES


@pytest.mark.parametrize("name", LABELLED_FIXTURES)
def test_audit_completes_on_every_labelled_fixture(name, fake_extractor, dirs):
    result = service.run_audit(FIXTURE_INPUTS / name, None, AuditSettings(llm_provider="mock"), **dirs)
    run = result.run
    assert run["status"] == "complete"
    data = service.load_run(result.run_dir)
    assert len(data.scores) == run["n_rows"] == run["validation"]["rows_kept"]
    assert data.scores.loc[data.scores["scored"], "fused_rank"].notna().all()
    assert 2 <= run["oof_folds"] <= 5
    assert run["n_scored"] < 200 and any("treat the scores as noisy" in w for w in run["warnings"])


def test_rare_class_fixture_marks_too_rare_rows(fake_extractor, dirs):
    result = service.run_audit(FIXTURE_INPUTS / "rare_class.csv", None, AuditSettings(llm_provider="mock"), **dirs)
    run = result.run
    data = service.load_run(result.run_dir)
    scores = data.scores
    rare = scores[scores["route_bucket"] == service.TOO_RARE_BUCKET]
    assert rare["given_label_name"].tolist() == ["weather"]
    assert not rare["scored"].any() and rare["fused_score"].isna().all() and rare["suggested_label"].isna().all()
    assert run["rare_classes"] == {"weather": 1}
    assert run["oof_folds"] == 3  # smallest scored class ("culture") has 3 rows
    assert run["n_scored"] == 48 and run["bucket_counts"][service.TOO_RARE_BUCKET] == 1
    assert "weather" in run["class_names"] and "weather" not in run["scored_class_names"]
    assert any("not scored: weather (1)" in w for w in run["warnings"])
    assert any("3-fold" in w for w in run["warnings"])
    rare_id = int(rare["sample_id"].iloc[0])
    assert rare_id not in set(data.neighbours["sample_id"]) | set(data.neighbours["neighbour_id"])
    assert rare_id in set(data.coords["sample_id"])  # still shown on the map
    # Suggestions and neighbour labels use the full class space (never point at an unscored class).
    scored = scores[scores["scored"]]
    assert set(scored["suggested_label_name"]) <= set(run["scored_class_names"])
    names = run["class_names"]
    assert all(names[i] == n for i, n in zip(data.neighbours["neighbour_label"], data.neighbours["neighbour_label_name"]))


def test_oof_fold_count_rule():
    assert service.oof_fold_count([100, 50, 7]) == 5
    assert service.oof_fold_count([100, 3]) == 3
    assert service.oof_fold_count([100, 2]) == 2
    assert service.oof_fold_count([100, 1]) == 2  # floor of 2 (1-row classes are excluded upstream)
    assert service.oof_fold_count([0, 40, 40]) == 5  # absent classes are ignored


def test_only_one_scorable_class_is_refused(tmp_path, fake_extractor, dirs):
    texts = [f"sentence number {i} about the topic" for i in range(25)]
    p = _csv(tmp_path / "one.csv", texts, ["a"] * 24 + ["b"])
    with pytest.raises(service.AuditError, match="fewer than 2 classes have at least 2"):
        service.run_audit(p, None, AuditSettings(), **dirs)


def test_large_enough_dataset_has_no_tiny_warning(tmp_path, fake_extractor, dirs):
    pairs = corpus(240)
    p = _csv(tmp_path / "mid.csv", [t for t, _ in pairs], [lab for _, lab in pairs])
    run = service.run_audit(p, None, AuditSettings(llm_provider="none"), **dirs).run
    assert run["oof_folds"] == 5 and not any("noisy" in w for w in run["warnings"])


def test_more_than_50_classes_disables_the_llm(tmp_path, fake_extractor, dirs):
    labels = [f"class_{i % 51:02d}" for i in range(153)]
    texts = [f"document {i} filed under {lab}" for i, lab in enumerate(labels)]
    p = _csv(tmp_path / "many.csv", texts, labels)
    result = service.run_audit(p, ColumnMapping(), AuditSettings(llm_provider="mock"), **dirs)
    run = result.run
    assert run["llm_provider"] == "mock" and run["llm_provider_effective"] == "none"
    assert "51 classes" in run["llm_judge"]["disabled_reason"]
    assert any("LLM judge is off" in w for w in run["warnings"])
    assert (service.load_run(result.run_dir).scores["llm_source"] == "none").all()


# ---------------------------------------------------------------------------
# Many classes: nearest-class reference block in the LLM judge
# ---------------------------------------------------------------------------


class RecordingClient:
    def __init__(self, class_names):
        self.class_names = class_names
        self.prompts: list[str] = []

    def complete(self, prompt, *, model_id):
        self.prompts.append(prompt)
        return json.dumps({"label": self.class_names[0], "confidence": 0.5, "rationale": "recorded"}), 10, 5


def _clustered_artifact(n_classes: int, per_class: int = 8, dim: int = 64):
    from datadoctor.extractors.cache import compute_sha1_hash
    from datadoctor.schema import DatasetArtifact

    rng = np.random.default_rng(3)
    centres = rng.standard_normal((n_classes, dim))
    labels = np.repeat(np.arange(n_classes), per_class)
    emb = centres[labels] + 0.05 * rng.standard_normal((len(labels), dim))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    texts = [f"text {i} of class {c}" for i, c in enumerate(labels)]
    art = DatasetArtifact(
        dataset_name="many", modality="text", sample_ids=np.arange(len(labels)), split=np.full(len(labels), "train"),
        raw_references=texts, sha1_hashes=np.array([compute_sha1_hash(t) for t in texts]),
        class_names=[f"c{c:02d}" for c in range(n_classes)], given_labels=labels.astype(np.int64),
        embeddings={"A": emb.astype(np.float32)},
    )
    buckets = np.full(len(labels), "auto_clear", dtype="<U12")
    buckets[[0, 9, 40]] = "llm_judge"
    art.route_bucket = buckets
    return art


def _judge(art, tmp_path, **kwargs):
    from datadoctor.router.llm_judge import run_llm_judge
    from datadoctor.router.sqlite_cache import LLMCacheDB

    client = RecordingClient(art.class_names)
    run_llm_judge(art, provider="mock", client=client, cache_db=LLMCacheDB(tmp_path / f"c{len(list(tmp_path.iterdir()))}.db"), **kwargs)
    return client.prompts


def test_more_than_20_classes_limits_the_reference_block(tmp_path):
    art = _clustered_artifact(25)
    limited = _judge(art, tmp_path, max_reference_classes=20)
    assert len(limited) == 3
    for prompt, sample in zip(limited, (0, 9, 40)):
        refs = [line for line in prompt.splitlines() if line.startswith("- [")]
        assert len(refs) == 20
        own_class = art.class_names[art.given_labels[sample]]
        assert any(line.startswith(f"- [{own_class}]") for line in refs)  # nearest classes include its own cluster
        assert all(f'"{name}"' in prompt for name in art.class_names)  # full class list is unchanged
    assert art.meta["llm_judge"]["reference_classes_per_prompt"] == 20
    full = _judge(_clustered_artifact(25), tmp_path)
    assert all(len([ln for ln in p.splitlines() if ln.startswith("- [")]) == 25 for p in full)


def test_reference_limit_leaves_prompts_unchanged_up_to_20_classes(tmp_path):
    """Rule 6: with <= 20 classes the product option produces the research runner's exact prompts."""
    art_default = _clustered_artifact(6)
    art_limited = _clustered_artifact(6)
    default = _judge(art_default, tmp_path)
    limited = _judge(art_limited, tmp_path, max_reference_classes=20)
    assert default == limited and len(default) == 3
    assert "reference_classes_per_prompt" not in art_limited.meta["llm_judge"]
    assert art_default.meta["llm_judge"] == art_limited.meta["llm_judge"]


# ---------------------------------------------------------------------------
# Multilingual profile and language check
# ---------------------------------------------------------------------------


def test_multilingual_profile(tmp_path, fake_extractor, dirs):
    settings = service.settings_for_profile("multilingual", llm_provider="none")
    assert (settings.backbone_a, settings.backbone_b) == ("multilingual_minilm_l12", "multilingual_e5_small")
    assert settings.profile == "multilingual" and AuditSettings().profile == "english"
    run = service.run_audit(FIXTURE_INPUTS / "clean.csv", None, settings, **dirs).run
    assert run["profile"] == "multilingual"
    assert fake_extractor.calls == ["multilingual_minilm_l12", "multilingual_e5_small"]
    with pytest.raises(service.AuditError):
        service.settings_for_profile("klingon")


def test_non_english_text_suggests_the_multilingual_profile(tmp_path):
    spanish = [f"El delantero marcó {i} goles en el derbi del sábado por la tarde." for i in range(30)]
    p = _csv(tmp_path / "es.csv", spanish, ["deporte", "economía", "ciencia"] * 10)
    ins = service.inspect_file(p)
    report = service.validate_input(ins, service.suggested_mapping(ins))
    assert report.language["suggest_multilingual"] and report.language["non_english_fraction"] == 1.0
    assert any("multilingual profile" in w for w in report.warnings)
    multi = service.validate_input(ins, service.suggested_mapping(ins), service.settings_for_profile("multilingual"))
    assert not any("multilingual profile" in w for w in multi.warnings)
    english = service.validate_input(service.inspect_file(FIXTURE_INPUTS / "clean.csv"),
                                     service.suggested_mapping(service.inspect_file(FIXTURE_INPUTS / "clean.csv")))
    assert not english.language["suggest_multilingual"]


def test_e5_backbone_gets_its_input_prefix(monkeypatch):
    import torch

    from datadoctor.extractors import text as text_mod

    seen = []

    class FakeTokenizer:
        def __call__(self, batch, **kw):
            seen.extend(batch)
            n = len(batch)
            return _Enc({"input_ids": torch.ones((n, 3), dtype=torch.long), "attention_mask": torch.ones((n, 3), dtype=torch.long)})

    class _Enc(dict):
        def to(self, device):
            return self

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            return (torch.ones((input_ids.shape[0], 3, 4)),)

    monkeypatch.setattr(text_mod.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: FakeTokenizer()))
    monkeypatch.setattr(text_mod.AutoModel, "from_pretrained", staticmethod(lambda *a, **k: FakeModel()))
    text_mod.extract_text_embeddings(["hola mundo"], "multilingual_e5_small", device="cpu")
    text_mod.extract_text_embeddings(["hello world"], "multilingual_minilm_l12", device="cpu")
    assert seen == ["query: hola mundo", "hello world"]


# ---------------------------------------------------------------------------
# Resumable extraction and the size guard (DD8)
# ---------------------------------------------------------------------------


def _artifact_for(texts):
    from datadoctor.io.loaders import load_from_dataframe

    df = pd.DataFrame({"text": texts, "label": ["a", "b"] * (len(texts) // 2) + ["a"] * (len(texts) % 2), "split": "train"})
    return load_from_dataframe(df, "text", "label", split_col="split")


def test_interrupted_extraction_resumes_from_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "EMBED_CHUNK_ROWS", 10)
    art = _artifact_for([f"text number {i}" for i in range(35)])
    reference = HashExtractor()(art.raw_references, "minilm_l6", fit_mask=None, model_revision="main")

    class Flaky(HashExtractor):
        def __call__(self, texts, backbone_id, **kw):
            if len(self.calls) == 2:
                self.calls.append("boom")
                raise KeyboardInterrupt("interrupted")
            return super().__call__(texts, backbone_id, **kw)

    flaky = Flaky()
    monkeypatch.setattr(service, "_extract", flaky)
    with pytest.raises(KeyboardInterrupt):
        service.get_text_embeddings(art, "minilm_l6", tmp_path)
    partial = next(tmp_path.glob("*.partial"))
    assert len(list(partial.glob("chunk_*.npy"))) == 2

    resumed = HashExtractor()
    monkeypatch.setattr(service, "_extract", resumed)
    stats, events = {}, []
    emb = service.get_text_embeddings(art, "minilm_l6", tmp_path, chunk_stats=stats, progress=lambda f, m: events.append(f))
    assert len(resumed.calls) == 2  # only chunks 3 and 4
    assert stats == {"chunks": 4, "resumed_chunks": 2}
    assert events == sorted(events) and events[-1] == 1.0
    assert not partial.exists()
    np.testing.assert_allclose(emb, reference, atol=2e-3)  # float16 cache rounding only

    again = HashExtractor()
    monkeypatch.setattr(service, "_extract", again)
    service.get_text_embeddings(art, "minilm_l6", tmp_path)
    assert again.calls == []


def test_stale_checkpoints_are_discarded(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "EMBED_CHUNK_ROWS", 10)
    art = _artifact_for([f"text number {i}" for i in range(25)])
    _, _, path, _ = service._embedding_cache_target(art, "minilm_l6", tmp_path, "user_text", "main")
    partial = service._partial_dir(path)
    partial.mkdir(parents=True)
    (partial / "manifest.json").write_text("{}", encoding="utf-8")
    np.save(partial / "chunk_00000.npy", np.zeros((10, 16), dtype=np.float32))
    fake = HashExtractor()
    monkeypatch.setattr(service, "_extract", fake)
    service.get_text_embeddings(art, "minilm_l6", tmp_path)
    assert len(fake.calls) == 3  # nothing reused from the stale manifest


def test_size_guard_offers_a_quick_audit(tmp_path, fake_extractor, dirs):
    pairs = corpus(3500)
    p = _csv(tmp_path / "big.csv", [t for t, _ in pairs], [lab for _, lab in pairs])
    ins = service.inspect_file(p)
    plan = service.plan_audit(ins, service.suggested_mapping(ins), cache_dir=dirs["cache_dir"], runs_dir=dirs["runs_dir"])
    assert plan.n_rows == 3500 and plan.needs_choice and plan.quick_rows == service.QUICK_AUDIT_ROWS
    assert plan.estimated_seconds > 0 and "default CPU rates" in plan.estimate_source
    assert "quick audit" in plan.message and not any(b["cached"] for b in plan.backbones.values())

    quick = service.run_audit(p, None, AuditSettings(max_rows=plan.quick_rows, llm_provider="none"), **dirs)
    assert quick.run["n_rows"] <= 2000

    full = service.run_audit(p, None, AuditSettings(llm_provider="none"), **dirs)
    assert full.run["n_rows"] == 3500
    cached_plan = service.plan_audit(ins, service.suggested_mapping(ins), cache_dir=dirs["cache_dir"], runs_dir=dirs["runs_dir"])
    assert not cached_plan.needs_choice and cached_plan.estimated_seconds == 0
    assert all(b["cached"] for b in cached_plan.backbones.values())


def test_size_guard_uses_measured_rates(tmp_path, fake_extractor, dirs):
    run_dir = dirs["runs_dir"] / "abc"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({
        "backbones": {"A": "minilm_l6", "B": "bge_small"}, "n_rows": 1000,
        "cache_stats": {"minilm_l6": {"hits": 0, "misses": 1}, "bge_small": {"hits": 0, "misses": 1}},
        "timings_s": {"embedding_A": 10.0, "embedding_B": 20.0},
    }), encoding="utf-8")
    ins = service.inspect_file(FIXTURE_INPUTS / "clean.csv")
    plan = service.plan_audit(ins, service.suggested_mapping(ins), cache_dir=dirs["cache_dir"], runs_dir=dirs["runs_dir"])
    assert plan.backbones["A"]["rows_per_s"] == 100.0 and plan.backbones["B"]["rows_per_s"] == 50.0
    assert plan.estimate_source == "estimate from earlier runs on this machine" and not plan.needs_choice


def test_progress_reports_inside_the_embedding_stage(tmp_path, monkeypatch, fake_extractor, dirs):
    monkeypatch.setattr(service, "EMBED_CHUNK_ROWS", 20)
    events = []
    service.run_audit(FIXTURE_INPUTS / "clean.csv", None, AuditSettings(llm_provider="none"),
                      progress_cb=lambda s, f, m: events.append((s, f, m)), **dirs)
    emb_a = [(f, m) for s, f, m in events if s == "embedding_A"]
    assert any("40/60 texts" in m for _, m in emb_a)
    fractions = [f for _, f, _ in events]
    assert fractions == sorted(fractions)


def test_run_records_performance_notes(fake_extractor, dirs):
    run = service.run_audit(FIXTURE_INPUTS / "clean.csv", None, AuditSettings(llm_provider="none"), **dirs).run
    perf = run["performance_rows_per_s"]
    assert {"embedding_A", "oof_A", "views"} <= set(perf) and all(v > 0 for v in perf.values())


# ---------------------------------------------------------------------------
# Map coordinates
# ---------------------------------------------------------------------------


@pytest.mark.umap
def test_umap_coordinates_are_deterministic():
    rng = np.random.default_rng(0)
    emb = np.repeat(rng.standard_normal((3, 32)), 20, axis=0) + 0.1 * rng.standard_normal((60, 32))
    xy1, method = service._coords_2d(emb, seed=42)
    xy2, _ = service._coords_2d(emb, seed=42)
    assert method == "umap" and xy1.shape == (60, 2)
    np.testing.assert_allclose(xy1, xy2, atol=1e-5)
    small, small_method = service._coords_2d(emb[:10], seed=42)
    assert small_method == "pca" and small.shape == (10, 2)


def test_coordinates_fall_back_to_pca_without_umap(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_umap(name, *args, **kwargs):
        if name == "umap":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(service, "UMAP_MIN_ROWS", 15)
    monkeypatch.setattr(builtins, "__import__", no_umap)
    xy, method = service._coords_2d(np.random.default_rng(1).standard_normal((40, 8)), seed=1)
    assert method == "pca" and np.isfinite(xy).all()


# ---------------------------------------------------------------------------
# 1,000-row end-to-end run with the real backbones (offline, mock LLM)
# ---------------------------------------------------------------------------


def _real_backbones_cached() -> bool:
    try:
        from transformers import AutoTokenizer

        from datadoctor.extractors.text import TEXT_BACKBONES

        for b in ("minilm_l6", "bge_small"):
            AutoTokenizer.from_pretrained(TEXT_BACKBONES[b]["model_name"], local_files_only=True)
        return True
    except Exception:
        return False


@pytest.mark.slow
@pytest.mark.umap
def test_thousand_row_csv_end_to_end_offline(tmp_path, monkeypatch, dirs):
    if not _real_backbones_cached():
        pytest.skip("MiniLM/BGE are not in the local Hugging Face cache; this test never downloads.")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    import socket

    def no_network(*args, **kwargs):
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    rng = np.random.default_rng(7)
    pairs = corpus(1000)
    labels = np.array([lab for _, lab in pairs], dtype=object)
    flip = rng.random(1000) < 0.15
    others = {"sport": ["finance", "tech"], "finance": ["sport", "tech"], "tech": ["sport", "finance"]}
    labels[flip] = [others[lab][rng.integers(2)] for lab in labels[flip]]
    p = _csv(tmp_path / "thousand.csv", [t for t, _ in pairs], labels)

    result = service.run_audit(p, None, AuditSettings(llm_provider="mock"), **dirs)
    run = result.run
    data = service.load_run(result.run_dir)
    assert run["n_rows"] == 1000 and run["n_scored"] == 1000 and run["oof_folds"] == 5
    assert run["coords_method"] == "umap"
    assert sum(run["bucket_counts"].values()) == 1000
    judged = data.scores["route_bucket"] == "llm_judge"
    assert (data.scores.loc[judged, "llm_source"] == "mock").all()
    assert len(data.coords) == 1000 and len(data.neighbours) == 5000


def test_default_tests_cannot_reach_the_network():
    """Regression guard for hangs: an outside connection fails fast, offline flags are set."""
    import os
    import socket

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    sock = socket.socket()
    try:
        with pytest.raises(OSError, match="network blocked"):
            sock.connect(("203.0.113.1", 443))
    finally:
        sock.close()
