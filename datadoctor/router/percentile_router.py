"""Noise-adaptive, train-local routing for the text LLM judge.

The router is deliberately a small pure routing layer: it does not load data
and it never considers test rows.  All output indices are local to the train
split, matching the arrays stored on :class:`DatasetArtifact`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from datadoctor.baselines.cleanlab_wrap import estimate_confident_joint_and_noise_rate
from datadoctor.schema import DatasetArtifact


@dataclass(frozen=True)
class RouterThresholds:
    """Adaptive percentile thresholds derived from the Confident Joint."""

    eta_hat: float
    tau_high: float
    tau_low: float
    delta_gap: float


def adaptive_thresholds(eta_hat: float, delta_gap: float = 0.35) -> RouterThresholds:
    """Return PRD thresholds after clipping an estimated noise rate."""
    if not np.isfinite(eta_hat):
        raise ValueError("estimated_noise_rate must be finite")
    if not 0.0 <= delta_gap <= 1.0:
        raise ValueError("delta_gap must be in [0, 1]")
    eta = float(np.clip(eta_hat, 0.05, 0.45))
    return RouterThresholds(
        eta_hat=eta,
        tau_high=1.0 - 0.5 * eta,
        tau_low=max(0.50, 1.0 - 2.5 * eta),
        delta_gap=float(delta_gap),
    )


def _train_vector(artifact: DatasetArtifact, name: str) -> np.ndarray:
    value = artifact.view_percentiles.get(name)
    if value is None:
        raise KeyError(f"View {name!r} percentiles must be populated before routing.")
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (artifact.n_train,):
        raise ValueError(f"View {name!r} must be a train-local vector of length N_train.")
    if not np.all(np.isfinite(vector)) or np.any((vector < 0.0) | (vector > 1.0)):
        raise ValueError(f"View {name!r} percentiles must be finite values in [0, 1].")
    return vector


def _refresh_noise_rate_from_confident_joint(artifact: DatasetArtifact) -> float:
    """Use OOF-A probabilities when supplied; otherwise retain stored estimate.

    This makes routing genuinely adaptive in the normal pipeline while keeping
    it usable for score-only exports where the OOF arrays were intentionally
    omitted.
    """
    probs = artifact.oof_probs.get("A")
    if probs is None:
        return float(artifact.estimated_noise_rate)
    probs = np.asarray(probs)
    expected = (artifact.n_train, len(artifact.class_names))
    if probs.shape != expected:
        raise ValueError(f"OOF probabilities for A must have shape {expected}.")
    _, eta_hat = estimate_confident_joint_and_noise_rate(
        artifact.given_labels[artifact.train_mask], probs
    )
    artifact.estimated_noise_rate = float(eta_hat)
    return float(eta_hat)


def assign_route_buckets(
    artifact: DatasetArtifact,
    budget_cap_fraction: float = 0.02,
    delta_gap: float = 0.35,
    *,
    recompute_eta_from_confident_joint: bool = True,
    router_mode: Literal["pairwise_v1v2", "spread3"] = "pairwise_v1v2",
    spread_delta: float = 0.30,
    min_u_rrf: float = 0.85,
) -> DatasetArtifact:
    """Assign mutually exclusive buckets in strict priority order.

    The cascade is ``auto_flag -> auto_clear -> disagreement_candidate -> human_queue``.
    Candidate disagreement rows are only converted to ``llm_judge`` after a stable
    descending fused-score sort and the hard budget cap is applied (never padded when
    fewer than ``budget`` candidates qualify). Over-cap candidates become ``human_queue``.
    """
    n_train = artifact.n_train
    if router_mode not in {"pairwise_v1v2", "spread3"}:
        raise ValueError(f"Unknown router_mode: {router_mode!r}")
    if not 0.0 <= float(budget_cap_fraction) <= 1.0:
        raise ValueError("budget_cap_fraction must be in [0, 1]")
    if not 0.0 <= float(spread_delta) <= 1.0:
        raise ValueError("spread_delta must be in [0, 1]")
    if not 0.0 <= float(min_u_rrf) <= 1.0:
        raise ValueError("min_u_rrf must be in [0, 1]")
    if n_train == 0:
        artifact.route_bucket = np.empty(0, dtype="<U12")
        return artifact

    eta_hat = (
        _refresh_noise_rate_from_confident_joint(artifact)
        if recompute_eta_from_confident_joint
        else float(artifact.estimated_noise_rate)
    )
    thresholds = adaptive_thresholds(eta_hat, delta_gap)
    u_v1, u_v2, u_v3 = (_train_vector(artifact, key) for key in ("v1", "v2", "v3"))
    fused = artifact.fused_score
    if fused is None:
        raise KeyError("artifact.fused_score must be populated before routing.")
    fused = np.asarray(fused, dtype=np.float64)
    if fused.shape != (n_train,) or not np.all(np.isfinite(fused)):
        raise ValueError("fused_score must be a finite train-local vector.")

    min_u = np.minimum(np.minimum(u_v1, u_v2), u_v3)
    max_u = np.maximum(np.maximum(u_v1, u_v2), u_v3)
    auto_flag = min_u >= thresholds.tau_high
    auto_clear_cond = (max_u <= thresholds.tau_low) & ~auto_flag

    if router_mode == "pairwise_v1v2":
        disagreement = (
            (np.maximum(u_v1, u_v2) >= thresholds.tau_high)
            & (np.abs(u_v1 - u_v2) >= thresholds.delta_gap)
        )
    else:
        if artifact.u_rrf is None:
            raise KeyError("artifact.u_rrf must be populated before spread3 routing.")
        u_rrf = np.asarray(artifact.u_rrf, dtype=np.float64)
        if u_rrf.shape != (n_train,):
            raise ValueError("u_rrf must be a train-local vector of length N_train.")
        spread = max_u - min_u
        disagreement = (u_rrf >= float(min_u_rrf)) & (spread >= float(spread_delta))

    candidates = disagreement & ~auto_flag & ~auto_clear_cond

    buckets = np.full(n_train, "human_queue", dtype="<U12")
    buckets[auto_clear_cond] = "auto_clear"
    buckets[candidates] = "human_queue"
    buckets[auto_flag] = "auto_flag"

    candidate_indices = np.flatnonzero(candidates)
    budget = int(np.floor(float(budget_cap_fraction) * n_train))
    n_candidates = int(candidate_indices.size)
    n_routed = 0
    if budget and n_candidates:
        # mergesort preserves train-local index order for equal RRF scores.
        order = candidate_indices[np.argsort(-fused[candidate_indices], kind="mergesort")]
        selected = order[:budget]
        buckets[selected] = "llm_judge"
        n_routed = int(selected.size)

    artifact.route_bucket = buckets
    artifact.meta["router_thresholds"] = {
        "eta_hat": thresholds.eta_hat,
        "tau_high": thresholds.tau_high,
        "tau_low": thresholds.tau_low,
        "delta_gap": thresholds.delta_gap,
        "router_mode": router_mode,
        "spread_delta": float(spread_delta),
        "min_u_rrf": float(min_u_rrf),
        "n_candidates": n_candidates,
        "n_routed": n_routed,
        "budget": budget,
        "coverage": float(n_routed / budget) if budget > 0 else 0.0,
    }
    return artifact


__all__ = ["RouterThresholds", "adaptive_thresholds", "assign_route_buckets"]
