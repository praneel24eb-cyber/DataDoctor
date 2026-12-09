"""Method registry and k/kappa ablation evaluator for benchmark cells."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from datadoctor.baselines.cleanlab_wrap import compute_cleanlab_scores
from datadoctor.baselines.deep_knn import compute_deep_knn_scores
from datadoctor.baselines.simifeat import compute_simifeat_scores
from datadoctor.detectors.v1_self_conf import compute_v1_scores
from datadoctor.detectors.v2_knn import compute_v2_scores
from datadoctor.detectors.v3_cross_probe import compute_v3_scores
from datadoctor.evaluation.metrics import evaluate_detection_metrics
from datadoctor.fusion.mean_rank import mean_percentile_fusion
from datadoctor.fusion.rrf import reciprocal_rank_fusion, scores_to_ranks_and_percentiles
from datadoctor.schema import DatasetArtifact

MethodFn = Callable[[DatasetArtifact, Dict[str, Any]], np.ndarray]

K_INDEPENDENT_SINGLETONS = ("v1", "v3", "loss_self_conf", "cleanlab_cl", "random")
K_DEPENDENT_BASE_METHODS = ("v2", "v2_B", "deep_knn", "simifeat_r")
RRF_K_AND_KAPPA_METHODS = ("rrf_v1_v2_v3", "rrf_v1_v2", "rrf_v2_v3", "rrf_v1_v2B_v3")
RRF_KAPPA_ONLY_METHODS = ("rrf_v1_v3",)
ALL_METHOD_IDS = (
    *K_INDEPENDENT_SINGLETONS,
    *K_DEPENDENT_BASE_METHODS,
    "mean_percentile",
    *RRF_KAPPA_ONLY_METHODS,
    *RRF_K_AND_KAPPA_METHODS,
)


def _score_v1(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    return compute_v1_scores(artifact)


def _score_v2(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    return compute_v2_scores(artifact, "A", k=int(params.get("k", 15)))


def _score_v2_B(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    return compute_v2_scores(artifact, "B", k=int(params.get("k", 15)))


def _score_v3(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    return compute_v3_scores(artifact)


def _score_cleanlab(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    labels_train = artifact.given_labels[artifact.train_mask]
    return compute_cleanlab_scores(labels_train, artifact.oof_probs["A"])


def _score_deep_knn(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    return compute_deep_knn_scores(artifact, "A", k=int(params.get("k", 15)))


def _score_simifeat(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    return compute_simifeat_scores(artifact, "A", k=int(params.get("k", 15)))


def _score_random(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    seed = int(params.get("seed", 42))
    return np.random.default_rng(seed).random(artifact.n_train).astype(np.float64)


def _ranks_for(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return scores_to_ranks_and_percentiles(scores)


def _score_rrf_subset(views: Tuple[str, ...]) -> MethodFn:
    def _fn(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
        k = int(params.get("k", 15))
        kappa = int(params.get("kappa", 60))
        view_scores = dict(params.get("view_scores_for_k") or {})
        if not view_scores:
            view_scores = {
                "v1": _score_v1(artifact, params),
                "v2": compute_v2_scores(artifact, "A", k=k),
                "v2_B": compute_v2_scores(artifact, "B", k=k),
                "v3": _score_v3(artifact, params),
            }
        ranks = {name: _ranks_for(view_scores[name])[0] for name in views}
        return reciprocal_rank_fusion(ranks, views, kappa=kappa, secondary_scores=view_scores["v1"])

    return _fn


def _score_mean_percentile(artifact: DatasetArtifact, params: Dict[str, Any]) -> np.ndarray:
    k = int(params.get("k", 15))
    view_scores = dict(params.get("view_scores_for_k") or {})
    if not view_scores:
        view_scores = {
            "v1": _score_v1(artifact, params),
            "v2": compute_v2_scores(artifact, "A", k=k),
            "v3": _score_v3(artifact, params),
        }
    percentiles = {name: _ranks_for(view_scores[name])[1] for name in ("v1", "v2", "v3")}
    return mean_percentile_fusion(percentiles, ("v1", "v2", "v3"))


METHOD_REGISTRY: Dict[str, MethodFn] = {
    "v1": _score_v1,
    "v2": _score_v2,
    "v3": _score_v3,
    "v2_B": _score_v2_B,
    "loss_self_conf": _score_v1,
    "cleanlab_cl": _score_cleanlab,
    "deep_knn": _score_deep_knn,
    "simifeat_r": _score_simifeat,
    "random": _score_random,
    "rrf_v1_v2_v3": _score_rrf_subset(("v1", "v2", "v3")),
    "rrf_v1_v2": _score_rrf_subset(("v1", "v2")),
    "rrf_v1_v3": _score_rrf_subset(("v1", "v3")),
    "rrf_v2_v3": _score_rrf_subset(("v2", "v3")),
    "rrf_v1_v2B_v3": _score_rrf_subset(("v1", "v2_B", "v3")),
    "mean_percentile": _score_mean_percentile,
}


def expected_method_rows_per_cell(config: Dict[str, Any]) -> int:
    """Return exact expected number of (method, k, kappa) rows emitted per cell."""
    det_cfg = config["detectors"]
    k_def = int(det_cfg["knn_k_default"])
    kap_def = int(det_cfg["rrf_k_default"])
    ks = sorted({int(k) for k in det_cfg.get("knn_k_ablations", [k_def])} | {k_def})
    kappas = sorted({int(k) for k in det_cfg.get("rrf_k_ablations", [kap_def])} | {kap_def})
    return (
        len(K_INDEPENDENT_SINGLETONS)
        + len(K_DEPENDENT_BASE_METHODS) * len(ks)
        + len(ks)  # mean_percentile
        + len(RRF_KAPPA_ONLY_METHODS) * len(kappas)
        + len(RRF_K_AND_KAPPA_METHODS) * (len(ks) + len(kappas) - 1)
    )


def evaluate_methods_and_ablations(
    artifact: DatasetArtifact,
    config: Dict[str, Any],
    cell_meta_cols: Dict[str, Any],
    cell_seed: int,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Evaluate all registered methods and k/kappa ablations without duplicating k-independent rows.

    Returns ``(metrics_df, default_scores_by_method)``.
    """
    det_cfg = config["detectors"]
    k_default = int(det_cfg["knn_k_default"])
    kappa_default = int(det_cfg["rrf_k_default"])
    k_ablations = sorted({int(k) for k in det_cfg.get("knn_k_ablations", [k_default])} | {k_default})
    kappa_ablations = sorted({int(kap) for kap in det_cfg.get("rrf_k_ablations", [kappa_default])} | {kappa_default})

    is_noisy = artifact.is_noisy
    if is_noisy is None:
        raise ValueError("Cell evaluation requires artifact.is_noisy.")
    eta_hat = float(artifact.estimated_noise_rate)
    eta_true = float(np.mean(is_noisy))

    rows: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, int, int]] = set()
    default_scores: Dict[str, np.ndarray] = {}

    def _emit(method_id: str, k_val: int, kappa_val: int, scores: np.ndarray) -> None:
        key = (method_id, int(k_val), int(kappa_val))
        if key in seen_keys:
            return
        seen_keys.add(key)
        if k_val == k_default and kappa_val == kappa_default:
            default_scores[method_id] = scores
        metrics = evaluate_detection_metrics(
            scores,
            is_noisy,
            estimated_noise_rate=eta_hat,
            true_noise_rate=eta_true,
        )
        rows.append(
            {
                **cell_meta_cols,
                "method": method_id,
                "k": int(k_val),
                "kappa": int(kappa_val),
                "eta_hat": eta_hat,
                "eta_true": eta_true,
                "eta_abs_error": abs(eta_hat - eta_true),
                **metrics,
            }
        )

    # 1. Precompute k-independent view scores once
    v1_scores = METHOD_REGISTRY["v1"](artifact, {"seed": cell_seed})
    v3_scores = METHOD_REGISTRY["v3"](artifact, {"seed": cell_seed})
    for m in K_INDEPENDENT_SINGLETONS:
        scores = v1_scores if m in {"v1", "loss_self_conf"} else (
            v3_scores if m == "v3" else METHOD_REGISTRY[m](artifact, {"seed": cell_seed})
        )
        _emit(m, k_default, kappa_default, scores)

    # 2. Precompute view_scores & ranks per k in k_ablations
    view_scores_by_k: Dict[int, Dict[str, np.ndarray]] = {}
    ranks_by_k: Dict[int, Dict[str, np.ndarray]] = {}
    pct_by_k: Dict[int, Dict[str, np.ndarray]] = {}
    r_v1, p_v1 = _ranks_for(v1_scores)
    r_v3, p_v3 = _ranks_for(v3_scores)

    for k_val in k_ablations:
        v2_scores = METHOD_REGISTRY["v2"](artifact, {"k": k_val})
        v2b_scores = METHOD_REGISTRY["v2_B"](artifact, {"k": k_val})
        dknn_scores = METHOD_REGISTRY["deep_knn"](artifact, {"k": k_val})
        simi_scores = METHOD_REGISTRY["simifeat_r"](artifact, {"k": k_val})

        _emit("v2", k_val, kappa_default, v2_scores)
        _emit("v2_B", k_val, kappa_default, v2b_scores)
        _emit("deep_knn", k_val, kappa_default, dknn_scores)
        _emit("simifeat_r", k_val, kappa_default, simi_scores)

        r_v2, p_v2 = _ranks_for(v2_scores)
        r_v2b, p_v2b = _ranks_for(v2b_scores)

        view_scores_by_k[k_val] = {"v1": v1_scores, "v2": v2_scores, "v2_B": v2b_scores, "v3": v3_scores}
        ranks_by_k[k_val] = {"v1": r_v1, "v2": r_v2, "v2_B": r_v2b, "v3": r_v3}
        pct_by_k[k_val] = {"v1": p_v1, "v2": p_v2, "v2_B": p_v2b, "v3": p_v3}

        _emit("mean_percentile", k_val, kappa_default, mean_percentile_fusion(pct_by_k[k_val], ("v1", "v2", "v3")))

    # 3. Evaluate RRF ablations across k (at kappa_default) and across kappa (at k_default)
    rrf_subsets = {
        "rrf_v1_v2_v3": ("v1", "v2", "v3"),
        "rrf_v1_v2": ("v1", "v2"),
        "rrf_v2_v3": ("v2", "v3"),
        "rrf_v1_v2B_v3": ("v1", "v2_B", "v3"),
    }
    for k_val in k_ablations:
        for method_id, views in rrf_subsets.items():
            s = reciprocal_rank_fusion(ranks_by_k[k_val], views, kappa=kappa_default, secondary_scores=v1_scores)
            _emit(method_id, k_val, kappa_default, s)

    for kap_val in kappa_ablations:
        s_v1v3 = reciprocal_rank_fusion(
            ranks_by_k[k_default], ("v1", "v3"), kappa=kap_val, secondary_scores=v1_scores
        )
        _emit("rrf_v1_v3", k_default, kap_val, s_v1v3)
        for method_id, views in rrf_subsets.items():
            s = reciprocal_rank_fusion(ranks_by_k[k_default], views, kappa=kap_val, secondary_scores=v1_scores)
            _emit(method_id, k_default, kap_val, s)

    return pd.DataFrame(rows), default_scores
