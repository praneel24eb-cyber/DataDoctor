"""Clean-test review-budget evaluation and Random/Oracle recovery bounds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Dict, Literal, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from datadoctor.schema import DatasetArtifact


DEFAULT_BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20)
DEFAULT_MODES = ("oracle_relabel", "remove", "ensemble_argmax_relabel")
LLM_BUDGET_CAP = 0.02


def _fit_and_eval_linear_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    c_reg: float = 1.0,
    device: Optional[str] = None,
) -> float:
    """Fit a lightweight multinomial probe and return accuracy on clean test data.

    This retraining evaluator deliberately uses CPU scikit-learn instead of
    importing the Phase-2 PyTorch OOF engine. It keeps evaluation usable in
    minimal environments and does not change detector/probe implementation.
    ``device`` remains an ignored compatibility argument for prior callers.
    """
    if len(x_train) == 0:
        return 0.0
    x_train = np.ascontiguousarray(x_train, dtype=np.float64)
    x_test = np.ascontiguousarray(x_test, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    if np.unique(y_train).size < 2:
        return float(np.mean(y_test == y_train[0]))
    probe = LogisticRegression(
        C=c_reg,
        max_iter=200,
        solver="lbfgs",
        random_state=0,
    )
    probe.fit(x_train, y_train)
    return float(probe.score(x_test, y_test))


def _budget_to_k(budget: float, n_train: int) -> int:
    if not 0.0 < float(budget) <= 1.0:
        raise ValueError("budget fractions must lie in (0, 1]")
    return max(1, min(n_train, int(np.floor(float(budget) * n_train))))


def _ranking_from_artifact(artifact: DatasetArtifact) -> np.ndarray:
    n_train = artifact.n_train
    if artifact.fused_score is not None:
        scores = np.asarray(artifact.fused_score)
    elif "v1" in artifact.view_scores:
        scores = np.asarray(artifact.view_scores["v1"])
    else:
        scores = np.zeros(n_train, dtype=np.float64)
    if scores.shape != (n_train,):
        raise ValueError("the ranking score must have one entry per training sample")
    return np.argsort(-scores, kind="mergesort")


def _ensemble_labels(artifact: DatasetArtifact, train_labels: np.ndarray) -> np.ndarray:
    n_train, n_classes = artifact.n_train, len(artifact.class_names)
    probs_a = np.asarray(artifact.oof_probs.get("A", np.zeros((n_train, n_classes))), dtype=np.float64)
    probs_b = np.asarray(artifact.oof_probs.get("B", probs_a), dtype=np.float64)
    if probs_a.shape != (n_train, n_classes) or probs_b.shape != (n_train, n_classes):
        raise ValueError("OOF probabilities must be train-local arrays of shape (N_train, C)")
    scores = probs_a + probs_b
    candidate_scores = scores.copy()
    candidate_scores[np.arange(n_train), train_labels] = -np.inf
    return candidate_scores.argmax(axis=1).astype(np.int64)


def llm_priority_order(
    artifact: DatasetArtifact,
    base_order: Optional[np.ndarray] = None,
    llm_confirmed_policy: Literal["demote", "ignore"] = "demote",
) -> np.ndarray:
    """Build the PRD's train-local auto-flag/accepted-LLM/fallback(/demoted) ordering.

    Accepted LLM predictions require ``llm_suggested_label != given_label`` (disagreement)
    and ``confidence >= 0.60``. Under ``llm_confirmed_policy == 'demote'``, samples where
    the LLM agrees with the given label at ``confidence >= 0.60`` are placed at the end of
    the repair priority order instead of consuming repair budget or ensemble relabelling.
    """
    if llm_confirmed_policy not in {"demote", "ignore"}:
        raise ValueError(f"Unknown llm_confirmed_policy: {llm_confirmed_policy!r}")
    n_train = artifact.n_train
    base = _ranking_from_artifact(artifact) if base_order is None else np.asarray(base_order)
    if base.shape != (n_train,):
        raise ValueError("base_order must contain each train-local index exactly once")
    if artifact.route_bucket is None:
        return base
    bucket = np.asarray(artifact.route_bucket)
    if bucket.shape != (n_train,):
        raise ValueError("route_bucket must be train-local")
    confidence = (
        np.zeros(n_train, dtype=np.float64)
        if artifact.llm_confidence is None
        else np.asarray(artifact.llm_confidence, dtype=np.float64)
    )
    labels = (
        np.full(n_train, -1, dtype=np.int64)
        if artifact.llm_suggested_label is None
        else np.asarray(artifact.llm_suggested_label, dtype=np.int64)
    )
    if confidence.shape != (n_train,) or labels.shape != (n_train,):
        raise ValueError("LLM outputs must be train-local")

    given_train = np.asarray(artifact.given_labels[artifact.train_mask], dtype=np.int64)
    routed_valid = (bucket == "llm_judge") & (labels >= 0) & (confidence >= 0.60)
    accepted_llm = routed_valid & (labels != given_train)
    confirmed_llm = routed_valid & (labels == given_train)
    auto_flag = bucket == "auto_flag"

    fused = np.asarray(artifact.fused_score) if artifact.fused_score is not None else -base.astype(float)
    auto_order = base[auto_flag[base]]
    llm_indices = np.flatnonzero(accepted_llm)
    llm_order = llm_indices[np.argsort(-(confidence[llm_indices] * fused[llm_indices]), kind="mergesort")]

    if llm_confirmed_policy == "demote":
        fallback = ~(auto_flag | accepted_llm | confirmed_llm)
        demoted_order = base[confirmed_llm[base]]
        return np.concatenate((auto_order, llm_order, base[fallback[base]], demoted_order)).astype(np.int64, copy=False)
    fallback = ~(auto_flag | accepted_llm)
    return np.concatenate((auto_order, llm_order, base[fallback[base]])).astype(np.int64, copy=False)


def review_recovery_bounds(
    ranking: np.ndarray,
    is_noisy: np.ndarray,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
) -> Dict[float, Dict[str, float]]:
    """Compute R(b) and its Random/Oracle bounds for an error-review ranking.

    ``R(b)`` is the fraction of all known corrupted train labels found within
    budget ``b``.  Random has expectation ``b``; Oracle obtains
    ``min(K, n_errors) / n_errors`` at K reviewed items.
    """
    order = np.asarray(ranking, dtype=np.int64)
    noisy = np.asarray(is_noisy, dtype=bool)
    n = noisy.size
    if order.shape != (n,) or set(order.tolist()) != set(range(n)):
        raise ValueError("ranking must be a permutation of train-local indices")
    n_errors = int(noisy.sum())
    result: Dict[float, Dict[str, float]] = {}
    for budget in budgets:
        k = _budget_to_k(float(budget), n)
        found = int(noisy[order[:k]].sum())
        rrf_recovery = 0.0 if n_errors == 0 else found / n_errors
        oracle = 0.0 if n_errors == 0 else min(k, n_errors) / n_errors
        result[float(budget)] = {
            "R(b)": float(rrf_recovery),
            "random_bound": float(k / n),
            "oracle_bound": float(oracle),
            "reviewed": float(k),
        }
    return result


def _resolve_ranking(artifact: DatasetArtifact, ranking: Optional[np.ndarray]) -> np.ndarray:
    if ranking is None:
        return _ranking_from_artifact(artifact)
    n_train = artifact.n_train
    arr = np.asarray(ranking)
    if arr.shape != (n_train,):
        raise ValueError(f"ranking must have shape ({n_train},), got {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer) and set(arr.tolist()) == set(range(n_train)):
        return arr.astype(np.int64, copy=False)
    scores = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("ranking scores must be finite")
    return np.argsort(-scores, kind="mergesort")


def evaluate_review_budget_curve(
    artifact: DatasetArtifact,
    budgets: Optional[Sequence[float]] = None,
    modes: Optional[Sequence[str]] = None,
    backbone_key: str = "A",
    llm_confirmed_policy: Literal["demote", "ignore"] = "demote",
    ranking: Optional[np.ndarray] = None,
) -> Dict[str, Dict[float, float]]:
    """Evaluate repairs on test data while mutating only train-local label copies.

    The returned accuracy curves include an unmodified ``0.0`` budget.  The
    associated ranking R(b), random bound, and oracle bound are stored in
    ``artifact.meta['review_recovery_bounds']`` without altering this stable
    return shape.
    """
    budget_values = tuple(DEFAULT_BUDGETS if budgets is None else budgets)
    mode_values = tuple(DEFAULT_MODES if modes is None else modes)
    allowed = {"oracle_relabel", "remove", "ensemble_argmax_relabel", "llm_relabel"}
    if not set(mode_values).issubset(allowed):
        raise ValueError(f"Unknown repair mode(s): {set(mode_values) - allowed}")
    if llm_confirmed_policy not in {"demote", "ignore"}:
        raise ValueError(f"Unknown llm_confirmed_policy: {llm_confirmed_policy!r}")
    if "llm_relabel" in mode_values and any(float(budget) > LLM_BUDGET_CAP for budget in budget_values):
        raise ValueError("llm_relabel is capped at the matched LLM budget B=2%; use ensemble_argmax_relabel above 2%.")
    if artifact.true_labels is None:
        raise ValueError("review-budget evaluation requires benchmark true_labels")
    if backbone_key not in artifact.embeddings:
        raise KeyError(f"embeddings for backbone {backbone_key!r} are unavailable")

    train_mask, test_mask = artifact.train_mask, artifact.test_mask
    n_train = artifact.n_train
    if n_train == 0 or artifact.n_test == 0:
        raise ValueError("review-budget evaluation requires non-empty train and test splits")
    features = np.asarray(artifact.embeddings[backbone_key])
    if features.shape[0] != len(artifact.split):
        raise ValueError("embedding rows must align with artifact samples")
    x_train, x_test = features[train_mask], features[test_mask]
    y_train = artifact.given_labels[train_mask].copy()
    y_clean_train = artifact.true_labels[train_mask]
    # Never evaluate against a potentially stale/corrupted `given_labels[test]`.
    y_clean_test = artifact.true_labels[test_mask]
    base_order = _resolve_ranking(artifact, ranking)
    ensemble = _ensemble_labels(artifact, y_train)
    llm_order = llm_priority_order(artifact, base_order, llm_confirmed_policy=llm_confirmed_policy)
    noisy = (
        np.asarray(artifact.is_noisy, dtype=bool)
        if artifact.is_noisy is not None
        else y_train != y_clean_train
    )
    if noisy.shape != (n_train,):
        raise ValueError("is_noisy must be train-local")
    artifact.meta["review_recovery_bounds"] = review_recovery_bounds(base_order, noisy, budget_values)

    n_classes = len(artifact.class_names)
    baseline = _fit_and_eval_linear_classifier(x_train, y_train, x_test, y_clean_test, n_classes)
    results: Dict[str, Dict[float, float]] = {mode: {0.0: baseline} for mode in mode_values}
    for budget in budget_values:
        k = _budget_to_k(float(budget), n_train)
        for mode in mode_values:
            indices = (llm_order if mode == "llm_relabel" else base_order)[:k]
            if mode == "remove":
                keep = np.ones(n_train, dtype=bool)
                keep[indices] = False
                score = _fit_and_eval_linear_classifier(
                    x_train[keep], y_train[keep], x_test, y_clean_test, n_classes
                )
            else:
                repaired = y_train.copy()
                if mode == "oracle_relabel":
                    repaired[indices] = y_clean_train[indices]
                elif mode == "ensemble_argmax_relabel":
                    repaired[indices] = ensemble[indices]
                else:  # llm_relabel
                    if artifact.llm_suggested_label is not None and artifact.llm_confidence is not None:
                        routed = (
                            (np.asarray(artifact.route_bucket) == "llm_judge")
                            if artifact.route_bucket is not None
                            else np.zeros(n_train, dtype=bool)
                        )
                        llm_lbl = np.asarray(artifact.llm_suggested_label, dtype=np.int64)
                        llm_conf = np.asarray(artifact.llm_confidence, dtype=np.float64)
                        valid_llm = routed & (llm_lbl >= 0) & (llm_conf >= 0.60)
                        accepted = valid_llm & (llm_lbl != y_train)
                        confirmed = valid_llm & (llm_lbl == y_train)
                        if llm_confirmed_policy == "demote":
                            repaired[indices] = np.where(confirmed[indices], y_train[indices], ensemble[indices])
                        else:
                            repaired[indices] = ensemble[indices]
                        use_llm = indices[accepted[indices]]
                        repaired[use_llm] = llm_lbl[use_llm]
                    else:
                        repaired[indices] = ensemble[indices]
                score = _fit_and_eval_linear_classifier(
                    x_train, repaired, x_test, y_clean_test, n_classes
                )
            results[mode][float(budget)] = score
    return results


__all__ = [
    "evaluate_review_budget_curve",
    "review_recovery_bounds",
    "llm_priority_order",
    "LLM_BUDGET_CAP",
]
