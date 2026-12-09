"""Reciprocal-rank fusion for the training-only detector views.

Ranks deliberately use SciPy's ``method='average'`` convention. This keeps
the view-level representation honest when a detector has ties, while the
final ranking is a strict, reproducible permutation for review queues.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Dict, Tuple

import numpy as np
from scipy.stats import rankdata

from datadoctor.schema import DatasetArtifact


CORE_VIEWS: Tuple[str, str, str] = ("v1", "v2", "v3")


def scores_to_ranks_and_percentiles(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return average descending ranks and suspicion percentiles for ``scores``.

    Higher score means more suspicious, hence rank one is most suspicious.
    A singleton receives percentile one, avoiding the otherwise undefined
    ``(N - rank) / (N - 1)`` expression.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be a one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must contain only finite values")

    n = values.size
    ranks = rankdata(-values, method="average").astype(np.float64, copy=False)
    if n <= 1:
        return ranks, np.ones(n, dtype=np.float64)
    return ranks, np.clip((n - ranks) / (n - 1), 0.0, 1.0)


def strict_rank(scores: np.ndarray) -> np.ndarray:
    """Return a 1-indexed descending rank permutation with stable tie handling."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be a one-dimensional array")
    # ``mergesort`` retains train-local index order only after V1 has been used
    # as the mandated secondary tie-breaker, making even complete ties stable.
    order = np.argsort(-values, kind="mergesort")
    result = np.empty(values.size, dtype=np.int64)
    result[order] = np.arange(1, values.size + 1, dtype=np.int64)
    return result


def reciprocal_rank_fusion(
    ranks: Mapping[str, np.ndarray],
    view_names: Sequence[str],
    *,
    kappa: int = 60,
    secondary_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Fuse precomputed average ranks using RRF and an optional V1 tie-breaker."""
    if kappa < 0:
        raise ValueError("kappa must be non-negative")
    if not view_names:
        raise ValueError("at least one view is required for RRF")

    first = np.asarray(ranks[view_names[0]], dtype=np.float64)
    if first.ndim != 1:
        raise ValueError("view ranks must be one-dimensional")
    fused = np.zeros(first.size, dtype=np.float64)
    for view_name in view_names:
        view_ranks = np.asarray(ranks[view_name], dtype=np.float64)
        if view_ranks.shape != first.shape:
            raise ValueError("all view ranks must have the same shape")
        fused += 1.0 / (float(kappa) + view_ranks)
    if secondary_scores is not None:
        v1 = np.asarray(secondary_scores, dtype=np.float64)
        if v1.shape != first.shape:
            raise ValueError("secondary_scores must match the view-rank shape")
        fused += 1e-9 * v1
    return fused


def _require_train_scores(artifact: DatasetArtifact, key: str) -> np.ndarray:
    try:
        scores = np.asarray(artifact.view_scores[key])
    except KeyError as exc:
        raise KeyError(f"Missing required fusion view: {key}") from exc
    if scores.shape != (artifact.n_train,):
        raise ValueError(
            f"view_scores[{key!r}] must have shape ({artifact.n_train},), got {scores.shape}"
        )
    return scores


def compute_rrf_fusion(artifact: DatasetArtifact, kappa: int = 60) -> DatasetArtifact:
    """Populate default RRF fields and all four view-independence comparisons.

    The comparisons are default ``RRF(V1,V2_A,V3)``, model-only
    ``RRF(V1,V3)``, Backbone-B geometry ``RRF(V1,V2_B,V3)``, and rank-based
    mean-percentile fusion. Every array is train-local.
    """
    n_train = artifact.n_train
    if n_train == 0:
        artifact.fused_score = np.empty(0, dtype=np.float64)
        artifact.fused_rank = np.empty(0, dtype=np.int64)
        artifact.u_rrf = np.empty(0, dtype=np.float64)
        artifact.meta["ablations"] = {}
        return artifact

    for key, raw_scores in artifact.view_scores.items():
        scores = np.asarray(raw_scores)
        if scores.shape != (n_train,):
            raise ValueError(
                f"view_scores[{key!r}] must have shape ({n_train},), got {scores.shape}"
            )
        ranks, percentiles = scores_to_ranks_and_percentiles(scores)
        artifact.view_ranks[key] = ranks
        artifact.view_percentiles[key] = percentiles

    for key in CORE_VIEWS:
        _require_train_scores(artifact, key)

    v1_scores = _require_train_scores(artifact, "v1")
    default = reciprocal_rank_fusion(
        artifact.view_ranks, CORE_VIEWS, kappa=kappa, secondary_scores=v1_scores
    )
    artifact.fused_score = default
    artifact.fused_rank = strict_rank(default)
    artifact.u_rrf = (
        np.ones(n_train, dtype=np.float64)
        if n_train == 1
        else (n_train - artifact.fused_rank) / (n_train - 1)
    )

    ablations: Dict[str, np.ndarray] = {
        "rrf_v1_v2_v3": default.copy(),
        "rrf_v1_v2": reciprocal_rank_fusion(
            artifact.view_ranks, ("v1", "v2"), kappa=kappa, secondary_scores=v1_scores
        ),
        "rrf_v1_v3": reciprocal_rank_fusion(
            artifact.view_ranks, ("v1", "v3"), kappa=kappa, secondary_scores=v1_scores
        ),
        "rrf_v2_v3": reciprocal_rank_fusion(
            artifact.view_ranks, ("v2", "v3"), kappa=kappa, secondary_scores=v1_scores
        ),
    }
    if "v2_B" in artifact.view_ranks:
        ablations["rrf_v1_v2B_v3"] = reciprocal_rank_fusion(
            artifact.view_ranks,
            ("v1", "v2_B", "v3"),
            kappa=kappa,
            secondary_scores=v1_scores,
        )

    from datadoctor.fusion.mean_rank import mean_percentile_fusion

    ablations["mean_percentile"] = mean_percentile_fusion(
        artifact.view_percentiles, CORE_VIEWS
    )
    artifact.meta["ablations"] = ablations
    return artifact
