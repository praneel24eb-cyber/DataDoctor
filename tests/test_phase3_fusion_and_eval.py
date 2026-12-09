"""Focused Phase-3 gate tests for fusion, metrics, and review recovery bounds."""

import numpy as np

from datadoctor.evaluation.bootstrap import compute_bootstrap_ci, paired_wilcoxon_test
from datadoctor.evaluation.budget_curve import review_recovery_bounds
from datadoctor.evaluation.metrics import (
    compute_spearman_rank_correlation_matrices,
    evaluate_detection_metrics,
)
from datadoctor.fusion.rrf import scores_to_ranks_and_percentiles
from datadoctor.fusion.rank_fusion import compute_rank_fusion
from datadoctor.schema import DatasetArtifact


def _artifact(view_scores):
    n = len(next(iter(view_scores.values())))
    return DatasetArtifact(
        dataset_name="phase3",
        modality="text",
        sample_ids=np.arange(n),
        split=np.array(["train"] * n),
        raw_references=[str(i) for i in range(n)],
        sha1_hashes=np.array([f"h{i}" for i in range(n)], dtype="<U40"),
        class_names=["zero", "one"],
        given_labels=np.zeros(n, dtype=np.int64),
        view_scores=view_scores,
    )


def test_phase3_rrf_uses_average_view_ranks_v1_ties_and_all_ablations():
    scores = np.array([0.9, 0.9, 0.3, 0.1])
    ranks, percentiles = scores_to_ranks_and_percentiles(scores)
    assert ranks.tolist() == [1.5, 1.5, 3.0, 4.0]
    assert percentiles[0] == percentiles[1]

    artifact = _artifact({"v1": scores, "v2": scores[::-1], "v3": scores, "v2_B": scores[::-1]})
    compute_rank_fusion(artifact)
    assert set(artifact.fused_rank) == {1, 2, 3, 4}
    assert np.all((artifact.u_rrf >= 0) & (artifact.u_rrf <= 1))
    assert {"rrf_v1_v2_v3", "rrf_v1_v3", "rrf_v1_v2B_v3", "mean_percentile"}.issubset(
        artifact.meta["ablations"]
    )


def test_phase3_metrics_cis_wilcoxon_and_spearman_matrices():
    noisy = np.array([True, True, False, False, False, False])
    scores = np.array([.99, .80, .40, .30, .20, .10])
    metrics = evaluate_detection_metrics(scores, noisy, estimated_noise_rate=2 / 6)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["precision_at_20pct"] == 1.0
    matrices = compute_spearman_rank_correlation_matrices(
        {"v1": scores, "v2": scores[::-1], "v3": scores, "v2_B": scores[::-1]}, noisy
    )
    assert matrices["clean"].shape == (4, 4)
    assert np.isclose(matrices["noisy"].loc["v1", "v3"], 1.0)

    point, lower, upper = compute_bootstrap_ci(
        lambda y, s: float(np.mean((s > .5) == y)), noisy, scores, n_bootstraps=40, seed=1
    )
    assert lower <= point <= upper
    statistic, p_value, n_nonzero = paired_wilcoxon_test(np.array([.9, .8, .7]), np.array([.7, .6, .5]))
    assert statistic >= 0 and 0 <= p_value <= 1 and n_nonzero == 3


def test_phase3_review_recovery_reports_random_and_oracle_bounds():
    noisy = np.array([True, False, True, False, False])
    bounds = review_recovery_bounds(np.array([0, 2, 1, 3, 4]), noisy, budgets=[.2, .4])
    assert bounds[.2]["R(b)"] == .5
    assert bounds[.2]["random_bound"] == .2
    assert bounds[.2]["oracle_bound"] == .5
    assert bounds[.4]["R(b)"] == bounds[.4]["oracle_bound"] == 1.0
