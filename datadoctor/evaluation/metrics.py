"""Train-split label-error ranking metrics and view-independence diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from datadoctor.evaluation.bootstrap import compute_bootstrap_ci, paired_wilcoxon_test


DEFAULT_K_FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.20)
DEFAULT_VIEW_PAIRS = (("v1", "v2"), ("v1", "v3"), ("v2", "v3"), ("v1", "v2_B"))


def _validated_arrays(scores: np.ndarray, is_noisy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(is_noisy, dtype=bool)
    if values.ndim != 1 or labels.ndim != 1 or values.shape != labels.shape:
        raise ValueError("scores and is_noisy must be one-dimensional arrays with the same shape")
    if values.size == 0:
        raise ValueError("metrics require at least one training sample")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    return values, labels


def _top_k(n: int, fraction: float) -> int:
    if not 0 < fraction <= 1:
        raise ValueError("K fractions must lie in (0, 1]")
    return max(1, min(n, int(np.floor(fraction * n))))


def precision_at_k(scores: np.ndarray, is_noisy: np.ndarray, k: int) -> float:
    """Precision among the ``k`` highest-scoring (most suspicious) samples."""
    values, labels = _validated_arrays(scores, is_noisy)
    if not 1 <= k <= values.size:
        raise ValueError("k must be between 1 and the number of samples")
    order = np.argsort(-values, kind="mergesort")
    return float(np.mean(labels[order[:k]]))


def recall_at_k(scores: np.ndarray, is_noisy: np.ndarray, k: int) -> float:
    """Recall among the ``k`` highest-scoring samples."""
    values, labels = _validated_arrays(scores, is_noisy)
    total = int(labels.sum())
    if total == 0:
        return 0.0
    if not 1 <= k <= values.size:
        raise ValueError("k must be between 1 and the number of samples")
    order = np.argsort(-values, kind="mergesort")
    return float(labels[order[:k]].sum() / total)


def evaluate_detection_metrics(
    scores: np.ndarray,
    is_noisy: np.ndarray,
    estimated_noise_rate: Optional[float] = None,
    true_noise_rate: Optional[float] = None,
    k_fractions: Sequence[float] = DEFAULT_K_FRACTIONS,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, P@K, R@K, P@errors, and estimated/true-rate F1.

    Undefined one-class AUROC/AUPRC cases receive transparent finite values
    (0.5/0.0 for no errors and 1.0/1.0 for all errors), so grid aggregation
    never silently drops a benchmark cell.
    """
    values, labels = _validated_arrays(scores, is_noisy)
    n = values.size
    n_errors = int(labels.sum())
    metrics: Dict[str, float] = {}

    if n_errors == 0:
        metrics["auroc"], metrics["auprc"] = 0.5, 0.0
    elif n_errors == n:
        metrics["auroc"], metrics["auprc"] = 1.0, 1.0
    else:
        metrics["auroc"] = float(roc_auc_score(labels, values))
        metrics["auprc"] = float(average_precision_score(labels, values))

    for fraction in k_fractions:
        k = _top_k(n, float(fraction))
        pct = int(round(100 * float(fraction)))
        metrics[f"precision_at_{pct}pct"] = precision_at_k(values, labels, k)
        metrics[f"recall_at_{pct}pct"] = recall_at_k(values, labels, k)
        # Original MVP aliases retained for downstream compatibility.
        metrics[f"p_at_{pct}pct"] = metrics[f"precision_at_{pct}pct"]
        metrics[f"r_at_{pct}pct"] = metrics[f"recall_at_{pct}pct"]

    metrics["precision_at_num_errors"] = (
        0.0 if n_errors == 0 else precision_at_k(values, labels, n_errors)
    )
    order = np.argsort(-values, kind="mergesort")
    eta = (n_errors / n) if estimated_noise_rate is None else float(estimated_noise_rate)
    eta = float(np.clip(eta, 0.0, 1.0))
    k_eta = max(1, min(n, int(np.floor(eta * n))))
    predictions = np.zeros(n, dtype=bool)
    predictions[order[:k_eta]] = True
    metrics["f1_at_estimated_noise_rate"] = float(f1_score(labels, predictions, zero_division=0))
    metrics["f1_at_noise_rate"] = metrics["f1_at_estimated_noise_rate"]

    if true_noise_rate is not None:
        eta_true = float(np.clip(float(true_noise_rate), 0.0, 1.0))
        k_true = max(1, min(n, int(np.floor(eta_true * n))))
        pred_true = np.zeros(n, dtype=bool)
        pred_true[order[:k_true]] = True
        metrics["f1_at_true_noise_rate"] = float(f1_score(labels, pred_true, zero_division=0))

    return metrics


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2:
        return 0.0
    rho, _ = spearmanr(left, right)
    return 0.0 if not np.isfinite(rho) else float(rho)


def compute_spearman_rank_correlation_matrices(
    view_scores: Mapping[str, np.ndarray], is_noisy: np.ndarray
) -> Dict[str, pd.DataFrame]:
    """Return overall, clean-only, and noisy-only Spearman matrices."""
    labels = np.asarray(is_noisy, dtype=bool)
    if labels.ndim != 1:
        raise ValueError("is_noisy must be one-dimensional")
    keys = list(view_scores)
    for key in keys:
        if np.asarray(view_scores[key]).shape != labels.shape:
            raise ValueError(f"view_scores[{key!r}] must match is_noisy shape")

    masks = {"all": np.ones(labels.size, dtype=bool), "clean": ~labels, "noisy": labels}
    matrices: Dict[str, pd.DataFrame] = {}
    for group, mask in masks.items():
        data = np.eye(len(keys), dtype=np.float64)
        for i, left_key in enumerate(keys):
            for j in range(i + 1, len(keys)):
                rho = _safe_spearman(
                    np.asarray(view_scores[left_key])[mask], np.asarray(view_scores[keys[j]])[mask]
                )
                data[i, j] = data[j, i] = rho
        matrices[group] = pd.DataFrame(data, index=keys, columns=keys)
    return matrices


def compute_spearman_correlations(
    view_scores: Dict[str, np.ndarray], is_noisy: np.ndarray
) -> Dict[str, Dict[str, float]]:
    """Compatibility pair table for the four mandated independence comparisons."""
    matrices = compute_spearman_rank_correlation_matrices(view_scores, is_noisy)
    result: Dict[str, Dict[str, float]] = {"all": {}, "clean": {}, "noisy": {}}
    for left, right in DEFAULT_VIEW_PAIRS:
        if left not in view_scores or right not in view_scores:
            continue
        key = f"{left}_{right}"
        for group, matrix in matrices.items():
            result[group][key] = float(matrix.loc[left, right])
    return result


__all__ = [
    "compute_bootstrap_ci",
    "paired_wilcoxon_test",
    "precision_at_k",
    "recall_at_k",
    "evaluate_detection_metrics",
    "compute_spearman_correlations",
    "compute_spearman_rank_correlation_matrices",
]
