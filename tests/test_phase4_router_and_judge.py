"""Phase 4 gate: adaptive routing, text-only prompts, and SQLite reuse."""

from pathlib import Path

import numpy as np
import pytest

from datadoctor.fusion.rank_fusion import compute_rank_fusion
from datadoctor.router.llm_judge import (
    ANCHORED_PROMPT_TEMPLATE,
    BLIND_PROMPT_TEMPLATE,
    DeterministicMockLLMClient,
    run_llm_judge,
)
from datadoctor.router.percentile_router import assign_route_buckets
from datadoctor.router.sqlite_cache import LLMCacheDB
from datadoctor.schema import DatasetArtifact


def _artifact(n: int = 100, with_embeddings: bool = False) -> DatasetArtifact:
    split = np.array(["train"] * n)
    labels = np.arange(n, dtype=np.int64) % 2
    artifact = DatasetArtifact(
        dataset_name="phase4",
        modality="text",
        sample_ids=np.arange(n),
        split=split,
        raw_references=[f"sample {i}" for i in range(n)],
        sha1_hashes=np.array([f"sha1-{i}" for i in range(n)], dtype="<U40"),
        class_names=["World", "Sports"],
        given_labels=labels,
    )
    v1 = np.full(n, 0.60)
    v2 = np.full(n, 0.60)
    v3 = np.full(n, 0.60)
    v1[0] = v2[0] = v3[0] = 0.90  # auto flag under eta=.45: high=.775
    v1[1] = v2[1] = v3[1] = 0.40  # auto clear
    v1[2:25], v2[2:25], v3[2:25] = 0.90, 0.20, 0.60  # disagreement
    artifact.view_scores = {"v1": v1, "v2": v2, "v3": v3}
    compute_rank_fusion(artifact)
    artifact.view_percentiles = {"v1": v1, "v2": v2, "v3": v3}
    # Every OOF prediction chooses the non-given class, forcing eta_hat=1 and
    # testing router clipping to the PRD maximum .45.
    probs = np.full((n, 2), 0.10, dtype=np.float32)
    probs[np.arange(n), 1 - labels] = 0.90
    artifact.oof_probs["A"] = probs
    if with_embeddings:
        rng = np.random.default_rng(4)
        embeddings = rng.normal(size=(n, 8)).astype(np.float32)
        artifact.embeddings["A"] = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return artifact


def test_adaptive_router_uses_confident_joint_disjoint_priority_and_two_percent_cap():
    artifact = _artifact()
    assign_route_buckets(artifact)

    assert artifact.meta["router_thresholds"]["eta_hat"] == pytest.approx(0.45)
    assert artifact.meta["router_thresholds"]["tau_high"] == pytest.approx(0.775)
    assert artifact.route_bucket[0] == "auto_flag"
    assert artifact.route_bucket[1] == "auto_clear"
    assert int(np.sum(artifact.route_bucket == "llm_judge")) == 2  # floor(.02 * 100)
    assert np.all(np.isin(artifact.route_bucket, ["auto_flag", "auto_clear", "llm_judge", "human_queue"]))
    assert int(np.sum(artifact.route_bucket[2:25] == "human_queue")) == 21


def test_prompt_braces_modes_and_deterministic_sqlite_reuse(tmp_path: Path):
    for template in (BLIND_PROMPT_TEMPLATE, ANCHORED_PROMPT_TEMPLATE):
        rendered = template.format(
            class_names='"World", "Sports"', reference_block="refs", target_text="text", given_label="World"
        )
        assert '{"label": "<exact category name>"' in rendered

    artifact = _artifact(n=20, with_embeddings=True)
    artifact.route_bucket = np.full(20, "auto_clear", dtype="<U12")
    artifact.route_bucket[3] = "llm_judge"
    cache = LLMCacheDB(tmp_path / "judge.db")
    client = DeterministicMockLLMClient(artifact.class_names)
    run_llm_judge(artifact, cache_db=cache, client=client, prompt_mode="blind")
    assert cache.get_token_summary()["total_queries"] == 1
    assert artifact.llm_suggested_label[3] >= 0

    # The same blind call is a cross-run cache hit; anchored is intentionally a
    # separate cache namespace because it exposes the existing label.
    run_llm_judge(artifact, cache_db=cache, client=client, prompt_mode="blind")
    assert cache.get_token_summary()["total_queries"] == 1
    run_llm_judge(artifact, cache_db=cache, client=client, prompt_mode="anchored")
    assert cache.get_token_summary()["total_queries"] == 2


def test_judge_rejects_vision_without_explicit_stretch_flag():
    artifact = _artifact(n=8, with_embeddings=True)
    artifact.modality = "vision"
    artifact.route_bucket = np.array(["llm_judge"] * 8)
    with pytest.raises(ValueError, match="scoped strictly to text datasets"):
        run_llm_judge(artifact)
