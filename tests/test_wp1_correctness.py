"""WP1 regression tests covering bugs B1-B18, D2, D4, D8, D9, D10."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

from benchmarks.run_grid import _attach_benchmark_embeddings, _prepare_scores, _run_smoke_cell
from datadoctor.baselines.deep_knn import compute_deep_knn_scores
from datadoctor.baselines.simifeat import compute_simifeat_scores
from datadoctor.detectors.v2_knn import build_knn_index, compute_v2_scores
from datadoctor.evaluation.budget_curve import evaluate_review_budget_curve, llm_priority_order
from datadoctor.evaluation.metrics import evaluate_detection_metrics
from datadoctor.extractors.text import extract_text_embeddings
from datadoctor.fusion.rank_fusion import compute_rank_fusion
from datadoctor.hygiene.scanner import calibrate_neardup_threshold, scan_dataset_hygiene
from datadoctor.hygiene.synthetic_dups import make_text_near_duplicates, split_duplicate_pairs
from datadoctor.io.loaders import load_from_dataframe
from datadoctor.noise.injectors import inject_noise_into_artifact
from datadoctor.router.llm_config import TokenBucketRateLimiter, call_with_retry, load_llm_config
from datadoctor.router.llm_judge import (
    DeterministicMockLLMClient,
    _extract_gemini_tokens,
    extract_clean_medoids,
    run_llm_judge,
)
from datadoctor.router.percentile_router import assign_route_buckets
from datadoctor.router.sqlite_cache import LLMCacheDB
from datadoctor.schema import DatasetArtifact


def _separable_artifact(n_train: int = 200, n_test: int = 60, n_classes: int = 4, dim: int = 24, seed: int = 7) -> DatasetArtifact:
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    labels = np.arange(n_total, dtype=np.int64) % n_classes
    centres = rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    emb_a = centres[labels] + 0.12 * rng.standard_normal((n_total, dim)).astype(np.float32)
    emb_a /= np.linalg.norm(emb_a, axis=1, keepdims=True)
    emb_b = centres[labels] + 0.15 * rng.standard_normal((n_total, dim)).astype(np.float32)
    emb_b /= np.linalg.norm(emb_b, axis=1, keepdims=True)
    return DatasetArtifact(
        dataset_name="wp1_sep",
        modality="text",
        sample_ids=np.arange(n_total, dtype=np.int64),
        split=np.array(["train"] * n_train + ["test"] * n_test),
        raw_references=[f"sample {i} text" for i in range(n_total)],
        sha1_hashes=np.array([f"h_{i:04d}" for i in range(n_total)], dtype="<U40"),
        class_names=[f"c{c}" for c in range(n_classes)],
        given_labels=labels.copy(),
        true_labels=labels.copy(),
        is_noisy=np.zeros(n_train, dtype=bool),
        embeddings={"A": emb_a, "B": emb_b},
    )


# ---------------------------------------------------------------------------
# 1.1 Confident Joint eta_hat in benchmark path (B1, D2)
# ---------------------------------------------------------------------------

def test_wp1_confident_joint_eta_hat_computed_and_used():
    art = _separable_artifact(n_train=300, n_test=60, n_classes=4, dim=24, seed=11)
    inject_noise_into_artifact(art, "symmetric", 0.40, seed=11)
    _prepare_scores(art, kappa=60, seed=11)

    assert art.estimated_noise_rate > 0.25, f"Expected eta_hat > 0.25 at 40% noise, got {art.estimated_noise_rate}"
    assert "confident_joint" in art.meta

    eta_true = float(np.mean(art.is_noisy))
    metrics = evaluate_detection_metrics(
        art.fused_score,
        art.is_noisy,
        estimated_noise_rate=art.estimated_noise_rate,
        true_noise_rate=eta_true,
    )
    assert "f1_at_estimated_noise_rate" in metrics
    assert "f1_at_true_noise_rate" in metrics
    assert metrics["f1_at_noise_rate"] == metrics["f1_at_estimated_noise_rate"]

    smoke_row = _run_smoke_cell(
        {"dataset": "smoke", "modality": "text", "noise_type": "symmetric", "noise_rate": 0.40, "seed": 11},
        kappa=60,
    )
    assert smoke_row["eta_hat"] > 0.20
    assert "eta_true" in smoke_row and "eta_abs_error" in smoke_row
    assert "f1_at_true_noise_rate" in smoke_row


# ---------------------------------------------------------------------------
# 1.2 Near-duplicate threshold calibration & synthetic_dups (B2)
# ---------------------------------------------------------------------------

def test_wp1_neardup_calibration_counts_fp_and_picks_conservative_threshold():
    # Plant a non-duplicate pair at sim=0.95 and a GT duplicate pair at sim=0.98
    emb = np.zeros((6, 4), dtype=np.float32)
    emb[0] = [1.0, 0.0, 0.0, 0.0]
    # GT pair (0, 1) with sim = 0.98
    emb[1] = [0.98, np.sqrt(1.0 - 0.98 ** 2), 0.0, 0.0]
    # Non-duplicate pair (2, 3) with sim = 0.952 (clearly above float32 0.95 boundary)
    emb[2] = [0.0, 0.0, 1.0, 0.0]
    emb[3] = [0.0, 0.0, 0.952, np.sqrt(1.0 - 0.952 ** 2)]
    # Distant fillers
    emb[4] = [0.0, 1.0, 0.0, 0.0]
    emb[5] = [0.0, 0.0, 0.0, 1.0]

    hashes = np.array([f"h{i}" for i in range(6)], dtype="<U40")
    cal = calibrate_neardup_threshold(
        emb,
        ground_truth_pairs={(0, 1)},
        sha1_hashes=hashes,
        k=3,
        mutual=True,
        threshold_candidates=np.linspace(0.90, 0.99, 10),
    )
    assert cal.threshold > 0.95
    assert cal.f1 == pytest.approx(1.0)
    low_rows = cal.table[cal.table["threshold"] <= 0.951]
    assert (low_rows["fp"] > 0).all()


def test_wp1_synthetic_dups_cal_and_heldout_split():
    base = [
        f"Reuters headline number {i} reports quarterly corporate earnings and revenue growth."
        for i in range(40)
    ]
    aug, gt_pairs = make_text_near_duplicates(base, n_pairs=10, seed=42)
    assert len(aug) == 50
    assert len(gt_pairs) == 10
    cal_pairs, held_pairs = split_duplicate_pairs(gt_pairs, val_fraction=0.5, seed=42)
    assert len(cal_pairs) == 5 and len(held_pairs) == 5
    assert cal_pairs.isdisjoint(held_pairs)

    emb = extract_text_embeddings(aug, "tfidf_svd384")
    from datadoctor.extractors.cache import compute_sha1_hash

    hashes = np.array([compute_sha1_hash(t) for t in aug], dtype="<U40")
    cal = calibrate_neardup_threshold(emb, cal_pairs, sha1_hashes=hashes, k=10)
    held_eval = calibrate_neardup_threshold(
        emb, held_pairs, sha1_hashes=hashes, k=10, threshold_candidates=np.array([cal.threshold])
    )
    assert 0.0 <= held_eval.f1 <= 1.0


# ---------------------------------------------------------------------------
# 1.3 Scanner robustness & actionable output (B3, B4, B5)
# ---------------------------------------------------------------------------

def test_wp1_hygiene_scanner_small_datasets_and_non_exclusive_pass3():
    rng = np.random.default_rng(1)
    for n_total in (1, 2, 5, 10):
        emb = rng.standard_normal((n_total, 8)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        art = DatasetArtifact(
            dataset_name=f"tiny_{n_total}",
            modality="text",
            sample_ids=np.arange(n_total),
            split=np.array(["train"] * n_total),
            raw_references=[f"t{i}" for i in range(n_total)],
            sha1_hashes=np.array([f"h{i}" for i in range(n_total)], dtype="<U40"),
            class_names=["a", "b"],
            given_labels=np.zeros(n_total, dtype=np.int64),
            embeddings={"A": emb},
        )
        rep = scan_dataset_hygiene(art, tau_dup=0.96, k_mutual=15)
        assert rep.summary["n_samples_affected"] == 0

    # B4: 20 exact copies of A sitting next to a true near-duplicate B must still find (A, B)
    n_copies = 20
    n_tot = n_copies + 2
    emb_b4 = np.zeros((n_tot, 4), dtype=np.float32)
    emb_b4[:n_copies] = [1.0, 0.0, 0.0, 0.0]
    emb_b4[n_copies] = [0.98, np.sqrt(1.0 - 0.98 ** 2), 0.0, 0.0]  # near dup of sample 0..19
    emb_b4[n_copies + 1] = [0.0, 0.0, 1.0, 0.0]
    hashes_b4 = np.array(["dup_hash"] * n_copies + ["near_hash", "other_hash"], dtype="<U40")
    art_b4 = DatasetArtifact(
        dataset_name="b4_test",
        modality="text",
        sample_ids=np.arange(n_tot),
        split=np.array(["train"] * (n_tot - 1) + ["test"]),
        raw_references=[f"r{i}" for i in range(n_tot)],
        sha1_hashes=hashes_b4,
        class_names=["a", "b"],
        given_labels=np.zeros(n_tot, dtype=np.int64),
        embeddings={"A": emb_b4},
    )
    rep_b4 = scan_dataset_hygiene(art_b4, tau_dup=0.96, k_mutual=5)
    near_pairs = {(p[0], p[1]) for p in rep_b4.near_duplicate_pairs}
    assert any(p[1] == n_copies for p in near_pairs)

    # B5: cross-split pair with conflicting labels carries BOTH cross_split_leak and label_conflict
    emb_b5 = np.eye(4, dtype=np.float32)
    art_b5 = DatasetArtifact(
        dataset_name="b5_test",
        modality="text",
        sample_ids=np.arange(4),
        split=np.array(["train", "train", "test", "test"]),
        raw_references=["a", "b", "a", "d"],
        sha1_hashes=np.array(["same", "h1", "same", "h3"], dtype="<U40"),
        class_names=["c0", "c1"],
        given_labels=np.array([0, 1, 1, 0], dtype=np.int64),
        embeddings={"A": emb_b5},
    )
    rep_b5 = scan_dataset_hygiene(art_b5, tau_dup=0.96, k_mutual=5)
    assert (0, 2) in [(a, b) for a, b, _ in rep_b5.cross_split_leakage_pairs]
    assert (0, 2) in rep_b5.label_conflict_pairs
    df_b5 = rep_b5.to_dataframe()
    issues_02 = set(df_b5[(df_b5["i"] == 0) & (df_b5["j"] == 2)]["issue"])
    assert {"exact_dup", "cross_split_leak", "label_conflict"}.issubset(issues_02)
    assert "per_split" in rep_b5.summary and rep_b5.summary["n_samples_affected"] == 2


# ---------------------------------------------------------------------------
# 1.4 Custom DataFrame / CSV loader (B6, B7, D8)
# ---------------------------------------------------------------------------

def test_wp1_custom_dataframe_loader_remapping_and_validation():
    df_int = pd.DataFrame(
        {
            "text": [f"doc {i}" for i in range(8)],
            "label": [1, 2, 3, 4, 1, 2, 3, 4],
            "split": ["train"] * 6 + ["test"] * 2,
        }
    )
    art = load_from_dataframe(df_int, text_col="text", label_col="label", split_col="split")
    assert art.class_names == ["1", "2", "3", "4"]
    assert set(art.given_labels.tolist()) == {0, 1, 2, 3}
    assert art.true_labels is None and art.is_noisy is None
    assert art.meta["label_mapping"] == {"1": 0, "2": 1, "3": 2, "4": 3}

    df_str = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "label": ["pos", "neg", "pos", "neg"],
            "true_label": ["neg", "neg", "pos", "neg"],
            "split": ["train", "train", "train", "test"],
        }
    )
    art_bm = load_from_dataframe(
        df_str, text_col="text", label_col="label", split_col="split", true_label_col="true_label"
    )
    assert art_bm.true_labels is not None
    assert art_bm.is_noisy.tolist() == [True, False, False]

    with pytest.raises(ValueError, match="Invalid split values"):
        load_from_dataframe(df_int.assign(split=["train"] * 7 + ["val"]), "text", "label", split_col="split")

    with pytest.raises(ValueError, match="Labels not found"):
        load_from_dataframe(df_int, "text", "label", class_names=["1", "2", "3"])


# ---------------------------------------------------------------------------
# 1.5 TF-IDF/SVD train-only fit (B8)
# ---------------------------------------------------------------------------

def test_wp1_tfidf_train_only_fit_isolation():
    texts_a = [
        "sports basketball match score",
        "world government treaty summit",
        "business market stocks earnings",
        "science quantum computer chip",
        "test alpha original sentence",
        "test beta original sentence",
    ]
    texts_b = texts_a[:4] + [
        "completely novel vocabulary xylophone zephyr",
        "unrelated astrophysics telescope nebula",
    ]
    fit_mask = np.array([True, True, True, True, False, False])
    with tempfile.TemporaryDirectory() as tmp:
        c1 = Path(tmp) / "tfidf_a.npy"
        emb_a = extract_text_embeddings(texts_a, "tfidf_svd384", cache_path=c1, fit_mask=fit_mask)
        emb_b = extract_text_embeddings(texts_b, "tfidf_svd384", fit_mask=fit_mask)
        assert (Path(tmp) / "tfidf_a_fit=train.npy").exists()
    assert np.allclose(emb_a[:4], emb_b[:4], atol=1e-6)


# ---------------------------------------------------------------------------
# 1.6 Backbone C only when IDN requests it (B9)
# ---------------------------------------------------------------------------

def test_wp1_backbone_c_extracted_only_for_idn(monkeypatch):
    import datadoctor.extractors.text as text_mod

    called = []

    def fake_extract(texts, backbone_id, cache_path=None, **kwargs):
        called.append(backbone_id)
        emb = np.ones((len(texts), 8), dtype=np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        return emb

    monkeypatch.setattr(text_mod, "extract_text_embeddings", fake_extract)
    art = _separable_artifact(n_train=20, n_test=10)
    ds_cfg = {"backbone_A": "minilm_l6", "backbone_B": "bge_small", "backbone_C": "tfidf_svd384"}

    with tempfile.TemporaryDirectory() as tmp:
        called.clear()
        art.embeddings = {}
        _attach_benchmark_embeddings(art, ds_cfg, Path(tmp), noise_type="symmetric")
        assert called == ["minilm_l6", "bge_small"]
        assert "C" not in art.embeddings

        called.clear()
        art.embeddings = {}
        _attach_benchmark_embeddings(art, ds_cfg, Path(tmp), noise_type="asymmetric")
        assert called == ["minilm_l6", "bge_small"]
        assert "C" not in art.embeddings

        called.clear()
        art.embeddings = {}
        _attach_benchmark_embeddings(art, ds_cfg, Path(tmp), noise_type="idn")
        assert called == ["minilm_l6", "bge_small", "tfidf_svd384"]
        assert "C" in art.embeddings


# ---------------------------------------------------------------------------
# 1.7 DatasetArtifact.validate() negative tests (B18)
# ---------------------------------------------------------------------------

def test_wp1_artifact_validate_negative_cases():
    base = _separable_artifact(n_train=10, n_test=4)

    bad_ids = _separable_artifact(n_train=10, n_test=4)
    bad_ids.sample_ids[1] = bad_ids.sample_ids[0]
    with pytest.raises(ValueError, match="unique"):
        bad_ids.validate("loaded")

    bad_split = _separable_artifact(n_train=10, n_test=4)
    bad_split.split[0] = "val"
    with pytest.raises(ValueError, match="split"):
        bad_split.validate("loaded")

    bad_label = _separable_artifact(n_train=10, n_test=4)
    bad_label.given_labels[0] = 99
    with pytest.raises(ValueError, match="given_labels"):
        bad_label.validate("loaded")

    bad_test = _separable_artifact(n_train=10, n_test=4)
    bad_test.given_labels[-1] = (bad_test.true_labels[-1] + 1) % 4
    with pytest.raises(ValueError, match="isolation"):
        bad_test.validate("loaded")

    bad_noisy = _separable_artifact(n_train=10, n_test=4)
    bad_noisy.is_noisy[0] = True
    with pytest.raises(ValueError, match="is_noisy"):
        bad_noisy.validate("loaded")

    bad_emb = _separable_artifact(n_train=10, n_test=4)
    bad_emb.embeddings["A"] = np.zeros((5, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="embeddings"):
        bad_emb.validate("loaded")

    bad_oof = _separable_artifact(n_train=10, n_test=4)
    bad_oof.oof_probs["A"] = np.zeros((5, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="oof_probs"):
        bad_oof.validate("loaded")

    with pytest.raises(ValueError, match="Scored stage"):
        base.validate("scored")

    scored = _separable_artifact(n_train=10, n_test=4)
    scored.view_scores = {"v1": np.ones(10), "v2": np.ones(10), "v3": np.ones(10)}
    compute_rank_fusion(scored)
    scored.validate("scored")

    with pytest.raises(ValueError, match="Routed stage"):
        scored.validate("routed")

    scored.route_bucket = np.array(["bad_bucket"] * 10)
    with pytest.raises(ValueError, match="route_bucket"):
        scored.validate("routed")


# ---------------------------------------------------------------------------
# 1.8 k-NN padding without repeated neighbours (B17)
# ---------------------------------------------------------------------------

def test_wp1_knn_no_repeated_neighbors_and_zero_valid_fallback():
    emb = np.eye(4, dtype=np.float32)
    emb = np.vstack([emb[0], emb[0], emb[0], emb[1]])  # First 3 are exact duplicates of sample 0
    hashes = np.array(["dup", "dup", "dup", "unique"], dtype="<U40")
    knn = build_knn_index(emb, hashes, k_max=3)

    assert knn.valid is not None
    # Sample 3 has 3 valid neighbours (0,1,2); samples 0,1,2 each have only 1 valid neighbour (3)
    assert int(knn.valid[0].sum()) == 1
    assert knn.indices[0, 0] == 3
    assert (knn.indices[0, 1:] == -1).all()
    assert not knn.valid[0, 1:].any()

    # Zero valid neighbours when all samples share the same SHA-1 hash
    art = DatasetArtifact(
        dataset_name="all_dup",
        modality="text",
        sample_ids=np.arange(4),
        split=np.array(["train"] * 4),
        raw_references=["same"] * 4,
        sha1_hashes=np.array(["same_hash"] * 4, dtype="<U40"),
        class_names=["c0", "c1"],
        given_labels=np.array([0, 1, 0, 1], dtype=np.int64),
        embeddings={"A": np.tile(emb[0], (4, 1))},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v2 = compute_v2_scores(art, "A", k=3)
        dknn = compute_deep_knn_scores(art, "A", k=3)
        simi = compute_simifeat_scores(art, "A", k=3)
    assert np.allclose(v2, 0.5) and np.allclose(dknn, 0.5) and np.allclose(simi, 0.5)
    assert len(caught) >= 3


# ---------------------------------------------------------------------------
# 1.9 LLM judge fixes (B11-B15, D4, D10)
# ---------------------------------------------------------------------------

def test_wp1_llm_confirmed_demotion_and_disagreement_rule():
    art = _separable_artifact(n_train=20, n_test=10, n_classes=2, dim=8, seed=3)
    t = art.train_mask
    art.given_labels[t] = 0
    art.true_labels[t] = 1
    art.is_noisy = art.given_labels[t] != art.true_labels[t]

    art.oof_probs["A"] = np.tile([0.2, 0.8], (20, 1)).astype(np.float32)
    art.oof_probs["B"] = np.tile([0.2, 0.8], (20, 1)).astype(np.float32)
    art.fused_score = np.linspace(1.0, 0.1, 20)
    art.fused_rank = np.arange(1, 21, dtype=np.int64)
    art.u_rrf = (20 - art.fused_rank) / 19.0
    art.route_bucket = np.array(["human_queue"] * 20, dtype="<U12")
    art.route_bucket[5] = "llm_judge"  # confirms given_label=0 at conf=0.95
    art.route_bucket[8] = "llm_judge"  # disagrees -> 1 at conf=0.95
    art.llm_suggested_label = np.full(20, -1, dtype=np.int64)
    art.llm_suggested_label[5] = 0
    art.llm_suggested_label[8] = 1
    art.llm_confidence = np.zeros(20, dtype=np.float32)
    art.llm_confidence[5] = 0.95
    art.llm_confidence[8] = 0.95

    order_demote = llm_priority_order(art, llm_confirmed_policy="demote")
    order_ignore = llm_priority_order(art, llm_confirmed_policy="ignore")
    assert order_demote[0] == 8  # disagreement accepted first
    assert order_demote[-1] == 5  # confirmed demoted to end
    assert order_ignore[0] == 8
    assert order_ignore[-1] != 5


def test_wp1_llm_parse_error_degraded_medoids_cache_v2_and_rate_limiter():
    art = _separable_artifact(n_train=16, n_test=4, n_classes=2, dim=8, seed=19)
    # Force reference pool degradation: invert labels every odd sample and give u_rrf >= 0.5
    art.given_labels[art.train_mask] = np.arange(16) % 2
    art.view_scores = {
        "v1": np.linspace(0.9, 0.1, 16),
        "v2": np.linspace(0.9, 0.1, 16),
        "v3": np.linspace(0.9, 0.1, 16),
    }
    compute_rank_fusion(art)
    # Set high u_rrf >= 0.5 on ALL samples so Tier 2 rejects every sample
    art.u_rrf = np.full(16, 0.80)
    art.route_bucket = np.array(["auto_clear"] * 16, dtype="<U12")
    art.route_bucket[2] = "llm_judge"

    medoids, refs, mhash, status = extract_clean_medoids(art)
    assert status["degraded"] is True
    assert all(m is None for m in medoids)
    assert refs == "" and mhash == "noref"

    captured_prompts = []

    class GarbageClient:
        def complete(self, prompt: str, *, model_id: str):
            captured_prompts.append(prompt)
            return "NOT JSON AT ALL", 50, 10

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "cache.db"
        # Seed a legacy llm_cache table lacking prompt_hash to verify B14 isolation
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE llm_cache (sample_sha1 TEXT, medoids_hash TEXT, model_id TEXT, prompt_mode TEXT)"
        )
        conn.commit()
        conn.close()

        cache = LLMCacheDB(db_path)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            run_llm_judge(art, cache_db=cache, client=GarbageClient())

        assert art.llm_suggested_label[2] == -1
        assert art.llm_confidence[2] == 0.0
        assert art.meta["llm_judge"]["parse_errors"] == 1
        assert art.meta["llm_judge"]["reference_pool_degraded"] is True
        assert art.meta["llm_judge"]["effective_prompt_mode"] == "blind_noref"
        assert "Verified reference examples" not in captured_prompts[0]
        assert "sample" not in captured_prompts[0].split("TARGET TEXT:")[0]

        # B14: Changing prompt template misses cache and writes a new query
        run_llm_judge(
            art,
            cache_db=cache,
            client=DeterministicMockLLMClient(art.class_names),
            prompt_template_override=(
                "Audit {class_names}. TARGET TEXT: \"{target_text}\" "
                "JSON: {{\"label\": \"<exact category name>\", \"confidence\": 0.9, \"rationale\": \"ok\"}}"
            ),
        )
        assert cache.get_token_summary()["total_queries"] == 2

        # Legacy table untouched
        conn = sqlite3.connect(str(db_path))
        legacy_cols = [r[1] for r in conn.execute("PRAGMA table_info(llm_cache)").fetchall()]
        conn.close()
        assert "prompt_hash" not in legacy_cols

        # human_queue degraded policy
        art2 = _separable_artifact(n_train=16, n_test=4, n_classes=2, dim=8, seed=19)
        art2.u_rrf = np.full(16, 0.80)
        art2.route_bucket = np.array(["auto_clear"] * 16, dtype="<U12")
        art2.route_bucket[2] = "llm_judge"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_llm_judge(art2, cache_db=cache, degraded_reference_policy="human_queue")
        assert art2.route_bucket[2] == "human_queue"
        assert art2.meta["llm_judge"]["usage"]["calls"] == 0

    # B15: Rate limiter with fake clock: N calls at 60 rpm take >= (N - 1) s
    clock = [0.0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    limiter = TokenBucketRateLimiter(max_rpm=60, time_fn=lambda: clock[0], sleep_fn=fake_sleep)
    for _ in range(5):
        limiter.acquire()
    assert clock[0] >= 4.0

    # Retry on 429
    attempts = [0]

    def flaky():
        attempts[0] += 1
        if attempts[0] < 3:
            raise RuntimeError("HTTP 429 rate limit")
        return "ok"

    assert call_with_retry(flaky, base_delay=0.01, sleep_fn=lambda _: None) == "ok"
    assert attempts[0] == 3

    # Gemini usage metadata + llm.yaml loader
    class FakeUsage:
        prompt_token_count = 120
        candidates_token_count = 35

    class FakeResp:
        usage_metadata = FakeUsage()

    assert _extract_gemini_tokens(FakeResp()) == (120, 35)
    assert "groq" in load_llm_config()["providers"]


# ---------------------------------------------------------------------------
# 1.10 Three-view spread router variant (D9)
# ---------------------------------------------------------------------------

def test_wp1_spread3_router_and_no_padding():
    n = 100
    u_v1 = np.full(n, 0.55)
    u_v2 = np.full(n, 0.56)
    u_v3 = np.full(n, 0.55)
    # Sample 4: V1 ~ V2 (~0.55 < tau_high), V3 high (0.96), spread=0.41, high u_rrf -> routed ONLY in spread3
    u_v3[4] = 0.96

    art = DatasetArtifact(
        dataset_name="spread_test",
        modality="text",
        sample_ids=np.arange(n),
        split=np.array(["train"] * n),
        raw_references=[f"r{i}" for i in range(n)],
        sha1_hashes=np.array([f"h{i}" for i in range(n)], dtype="<U40"),
        class_names=["a", "b"],
        given_labels=np.zeros(n, dtype=np.int64),
        estimated_noise_rate=0.10,
        view_scores={"v1": u_v1, "v2": u_v2, "v3": u_v3},
    )
    compute_rank_fusion(art)
    art.view_percentiles = {"v1": u_v1, "v2": u_v2, "v3": u_v3}
    art.u_rrf[4] = 0.95

    assign_route_buckets(
        art, budget_cap_fraction=0.05, recompute_eta_from_confident_joint=False, router_mode="pairwise_v1v2"
    )
    assert art.route_bucket[4] != "llm_judge"
    assert art.meta["router_thresholds"]["n_routed"] == 0

    assign_route_buckets(
        art,
        budget_cap_fraction=0.05,
        recompute_eta_from_confident_joint=False,
        router_mode="spread3",
        spread_delta=0.30,
        min_u_rrf=0.85,
    )
    assert art.route_bucket[4] == "llm_judge"
    meta = art.meta["router_thresholds"]
    assert meta["n_routed"] == 1 and meta["budget"] == 5 and meta["coverage"] == pytest.approx(0.20)
