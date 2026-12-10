"""Single benchmark cell execution: scoring, ablations, routing precision, budget curves."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from benchmarks.runner.methods import evaluate_methods_and_ablations
from benchmarks.runner.providers import ArtifactProvider
from datadoctor.baselines.cleanlab_wrap import estimate_confident_joint_and_noise_rate
from datadoctor.detectors.oof_probe import compute_oof_probabilities
from datadoctor.detectors.v2_knn import build_knn_index
from datadoctor.evaluation.budget_curve import evaluate_review_budget_curve
from datadoctor.evaluation.metrics import compute_spearman_rank_correlation_matrices
from datadoctor.fusion.rrf import compute_rrf_fusion
from datadoctor.noise.injectors import inject_noise_into_artifact
from datadoctor.router.percentile_router import assign_route_buckets


@dataclass
class CellResult:
    """All per-cell tables and metadata emitted by ``run_cell``."""

    cell_id: str
    method_metrics: pd.DataFrame
    spearman: pd.DataFrame
    routing: Optional[pd.DataFrame]
    budget_curves: pd.DataFrame
    cell_meta: Dict[str, Any]
    default_grid_row: Dict[str, Any]


def _cell_meta_columns(cell: Dict[str, Any], artifact_data_seed: int, n_train: int, noise_meta: Dict[str, Any]) -> Dict[str, Any]:
    is_synthetic = "noise_type" in cell
    noise_type = str(cell.get("noise_type", cell.get("label_type", "real_noise")))
    noise_rate = float(cell["noise_rate"]) if is_synthetic else float(noise_meta.get("empirical_noise_rate", np.nan))
    source_eta = float(noise_meta.get("source_eta", noise_rate))
    global_eta = float(noise_meta.get("global_eta", noise_rate))
    return {
        "dataset": str(cell["dataset"]),
        "benchmark_kind": str(cell.get("benchmark_kind", "synthetic" if is_synthetic else "real_noise")),
        "noise_type": noise_type,
        "noise_rate": noise_rate,
        "source_eta": source_eta,
        "global_eta": global_eta,
        "label_type": str(cell.get("label_type", "synthetic")),
        "seed": int(cell["seed"]),
        "data_seed": int(artifact_data_seed),
        "n_train": int(n_train),
    }


def _evaluate_routing_strategies(
    artifact,
    cell_meta_cols: Dict[str, Any],
    seed: int,
    budget_cap_fraction: float = 0.02,
    spread_deltas: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35),
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute zero-LLM routing precision/recall at equal n_routed and per-bucket noise rates."""
    is_noisy = np.asarray(artifact.is_noisy, dtype=bool)
    n_train = artifact.n_train
    n_errors = int(is_noisy.sum())
    fused = np.asarray(artifact.fused_score, dtype=np.float64)
    rrf_order = np.argsort(-fused, kind="mergesort")

    configs_to_run: List[tuple[str, float]] = [("pairwise_v1v2", 0.35)]
    configs_to_run.extend(("spread3", float(d)) for d in spread_deltas)

    rows: List[Dict[str, Any]] = []
    thresholds_by_mode: Dict[str, Any] = {}

    for router_mode, delta in configs_to_run:
        if router_mode == "pairwise_v1v2":
            assign_route_buckets(
                artifact,
                budget_cap_fraction=budget_cap_fraction,
                delta_gap=delta,
                recompute_eta_from_confident_joint=False,
                router_mode="pairwise_v1v2",
            )
        else:
            assign_route_buckets(
                artifact,
                budget_cap_fraction=budget_cap_fraction,
                recompute_eta_from_confident_joint=False,
                router_mode="spread3",
                spread_delta=delta,
                min_u_rrf=0.85,
            )

        t_meta = dict(artifact.meta["router_thresholds"])
        cfg_key = router_mode if router_mode == "pairwise_v1v2" else f"spread3_d{delta:.2f}"
        thresholds_by_mode[cfg_key] = t_meta

        buckets = np.asarray(artifact.route_bucket)
        n_routed = int(t_meta["n_routed"])
        n_candidates = int(t_meta["n_candidates"])
        budget = int(t_meta["budget"])
        coverage = float(t_meta["coverage"])

        bucket_stats: Dict[str, Any] = {}
        for bname in ("auto_flag", "llm_judge", "human_queue", "auto_clear"):
            bmask = buckets == bname
            bcount = int(bmask.sum())
            bucket_stats[f"n_{bname}"] = bcount
            bucket_stats[f"noise_rate_{bname}"] = float(is_noisy[bmask].mean()) if bcount > 0 else np.nan

        # Equal-size selection strategies (D5)
        dis_sel = np.flatnonzero(buckets == "llm_judge")
        top_sel = rrf_order[:n_routed]
        non_autoflag_order = rrf_order[buckets[rrf_order] != "auto_flag"]
        top_excl_sel = non_autoflag_order[:n_routed]
        rand_sel = (
            np.random.default_rng(seed).choice(n_train, size=n_routed, replace=False)
            if n_routed > 0
            else np.empty(0, dtype=np.int64)
        )

        selections = {
            "disagreement": dis_sel,
            "top_b_rrf": top_sel,
            "top_b_rrf_excl_autoflag": top_excl_sel,
            "random_b": rand_sel,
        }
        for strategy, sel in selections.items():
            sel_count = int(len(sel))
            prec = float(is_noisy[sel].mean()) if sel_count > 0 else 0.0
            rec = float(is_noisy[sel].sum() / n_errors) if (n_errors > 0 and sel_count > 0) else 0.0
            rows.append(
                {
                    **cell_meta_cols,
                    "router_mode": router_mode,
                    "spread_delta": float(delta),
                    "strategy": strategy,
                    "n_candidates": n_candidates,
                    "n_routed": n_routed,
                    "budget": budget,
                    "coverage": coverage,
                    "precision": prec,
                    "recall": rec,
                    **bucket_stats,
                }
            )

    return pd.DataFrame(rows), thresholds_by_mode


def run_cell(
    cell: Dict[str, Any],
    config: Dict[str, Any],
    provider: ArtifactProvider,
    cache_dir: Path,
    cell_id: str,
    cache_stats: Optional[dict] = None,
) -> CellResult:
    """Execute one benchmark cell end-to-end with timing, strict train/test isolation, and ablations."""
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    artifact = provider.load(cell, cache_dir, cache_stats=cache_stats)
    timings["load_and_embeddings_s"] = time.perf_counter() - t0

    data_seed = int(artifact.meta.get("data_seed", config.get("datasets", {}).get(cell["dataset"], {}).get("data_seed", 42)))
    cell_seed = int(cell["seed"])

    t0 = time.perf_counter()
    if "noise_type" in cell:
        inject_noise_into_artifact(artifact, str(cell["noise_type"]), float(cell["noise_rate"]), seed=cell_seed)
    artifact.validate("loaded")
    timings["noise_injection_s"] = time.perf_counter() - t0

    noise_meta = dict(artifact.meta.get("noise_injection", {}))
    if not noise_meta and artifact.is_noisy is not None:
        noise_meta = {"empirical_noise_rate": float(np.mean(artifact.is_noisy))}

    train_mask = artifact.train_mask
    labels_train = artifact.given_labels[train_mask]
    n_classes = len(artifact.class_names)

    t0 = time.perf_counter()
    artifact.oof_probs["A"] = compute_oof_probabilities(
        artifact.embeddings["A"][train_mask], labels_train, n_classes, seed=cell_seed
    )
    artifact.oof_probs["B"] = compute_oof_probabilities(
        artifact.embeddings["B"][train_mask], labels_train, n_classes, seed=cell_seed
    )
    cj_mat, eta_hat = estimate_confident_joint_and_noise_rate(labels_train, artifact.oof_probs["A"])
    artifact.estimated_noise_rate = float(eta_hat)
    artifact.meta["confident_joint"] = cj_mat
    timings["oof_and_cj_s"] = time.perf_counter() - t0

    # Build k-NN indices ONCE at k_max = max(knn_k_ablations)
    t0 = time.perf_counter()
    k_default = int(config["detectors"]["knn_k_default"])
    kappa_default = int(config["detectors"]["rrf_k_default"])
    k_max = max(int(k) for k in config["detectors"].get("knn_k_ablations", [k_default]))
    hashes_train = artifact.sha1_hashes[train_mask]
    artifact.knn_cache["A"] = build_knn_index(artifact.embeddings["A"][train_mask], hashes_train, k_max=k_max)
    artifact.knn_cache["B"] = build_knn_index(artifact.embeddings["B"][train_mask], hashes_train, k_max=k_max)
    timings["knn_build_s"] = time.perf_counter() - t0

    cell_meta_cols = _cell_meta_columns(cell, data_seed, artifact.n_train, noise_meta)

    t0 = time.perf_counter()
    scoring_config = config
    cifar_sweep_seeds = {int(seed) for seed in config.get("cifar_sweep_seeds", (42, 43, 44))}
    run_cifar_sweeps = not str(cell["dataset"]).startswith("cifar") or cell_seed in cifar_sweep_seeds
    if not run_cifar_sweeps:
        scoring_config = dict(config)
        scoring_config["detectors"] = dict(config["detectors"])
        scoring_config["detectors"]["knn_k_ablations"] = [int(config["detectors"]["knn_k_default"])]
        scoring_config["detectors"]["rrf_k_ablations"] = [int(config["detectors"]["rrf_k_default"])]
    method_df, default_scores = evaluate_methods_and_ablations(artifact, scoring_config, cell_meta_cols, cell_seed)
    # Populate canonical default-k / default-kappa view scores and fused fields on artifact
    artifact.view_scores["v1"] = default_scores["v1"]
    artifact.view_scores["v2"] = default_scores["v2"]
    artifact.view_scores["v2_B"] = default_scores["v2_B"]
    artifact.view_scores["v3"] = default_scores["v3"]
    compute_rrf_fusion(artifact, kappa=kappa_default)
    artifact.validate("scored")
    timings["scoring_and_ablations_s"] = time.perf_counter() - t0

    # Spearman correlation matrices in long format
    t0 = time.perf_counter()
    spearman_mats = compute_spearman_rank_correlation_matrices(artifact.view_scores, artifact.is_noisy)
    spearman_rows: List[Dict[str, Any]] = []
    for group_name, mat in spearman_mats.items():
        for vi in mat.index:
            for vj in mat.columns:
                spearman_rows.append(
                    {
                        **cell_meta_cols,
                        "group": group_name,
                        "view_i": str(vi),
                        "view_j": str(vj),
                        "rho": float(mat.loc[vi, vj]),
                    }
                )
    spearman_df = pd.DataFrame(spearman_rows)
    timings["spearman_s"] = time.perf_counter() - t0

    # Text routing comparison (no LLM calls)
    t0 = time.perf_counter()
    routing_df: Optional[pd.DataFrame] = None
    router_thresholds: Dict[str, Any] = {}
    if artifact.modality == "text":
        routing_df, router_thresholds = _evaluate_routing_strategies(artifact, cell_meta_cols, seed=cell_seed)
        # Leave artifact routed with default pairwise_v1v2
        assign_route_buckets(
            artifact,
            budget_cap_fraction=0.02,
            recompute_eta_from_confident_joint=False,
            router_mode="pairwise_v1v2",
        )
        artifact.validate("routed")
    timings["routing_s"] = time.perf_counter() - t0

    # Budget curves for rrf_v1_v2_v3, cleanlab_cl, random
    t0 = time.perf_counter()
    budgets = [float(b) for b in config["budget_curve"]["budgets"]]
    modes = [
        m
        for m in config["budget_curve"]["repair_modes"]
        if m in {"oracle_relabel", "remove", "ensemble_argmax_relabel"}
    ]
    bc_rows: List[Dict[str, Any]] = []
    rrf_bounds_5pct: Dict[str, float] = {}
    if run_cifar_sweeps:
        for ordering_name in ("rrf_v1_v2_v3", "cleanlab_cl", "random"):
            ranking_scores = default_scores[ordering_name]
            curves = evaluate_review_budget_curve(
                artifact,
                budgets=budgets,
                modes=modes,
                backbone_key="A",
                ranking=ranking_scores,
            )
            bounds = artifact.meta.get("review_recovery_bounds", {})
            if ordering_name == "rrf_v1_v2_v3" and 0.05 in bounds:
                rrf_bounds_5pct = dict(bounds[0.05])
            for mode_name, vals in curves.items():
                for b_val, acc in vals.items():
                    bnd = bounds.get(float(b_val), {}) if float(b_val) > 0 else {}
                    bc_rows.append(
                        {
                            **cell_meta_cols,
                            "ordering": ordering_name,
                            "mode": mode_name,
                            "budget": float(b_val),
                            "clean_test_accuracy": float(acc),
                            "R_b": bnd.get("R(b)"),
                            "random_bound": bnd.get("random_bound"),
                            "oracle_bound": bnd.get("oracle_bound"),
                        }
                    )
    budget_columns = [
        *cell_meta_cols.keys(),
        "ordering",
        "mode",
        "budget",
        "clean_test_accuracy",
        "R_b",
        "random_bound",
        "oracle_bound",
    ]
    budget_df = pd.DataFrame(bc_rows, columns=budget_columns)
    timings["budget_curves_s"] = time.perf_counter() - t0

    # Build backward-compatible default summary row for grid_results.csv
    default_mask = (
        (method_df["method"] == "rrf_v1_v2_v3")
        & (method_df["k"] == k_default)
        & (method_df["kappa"] == kappa_default)
    )
    default_grid_row = method_df.loc[default_mask].iloc[0].to_dict()
    if rrf_bounds_5pct:
        default_grid_row["R_at_5pct"] = float(rrf_bounds_5pct["R(b)"])
        default_grid_row["random_bound_5pct"] = float(rrf_bounds_5pct["random_bound"])
        default_grid_row["oracle_bound_5pct"] = float(rrf_bounds_5pct["oracle_bound"])
    for group_name in ("clean", "noisy"):
        sub = spearman_df[spearman_df["group"] == group_name]
        for vi, vj in (("v1", "v2"), ("v1", "v3"), ("v2", "v3"), ("v1", "v2_B")):
            hit = sub[(sub["view_i"] == vi) & (sub["view_j"] == vj)]
            if not hit.empty:
                default_grid_row[f"rho_{group_name}_{vi}_{vj}"] = float(hit.iloc[0]["rho"])

    # Serialize transition matrix & confident joint cleanly to JSON-friendly lists
    serial_noise_meta = {}
    for k, v in noise_meta.items():
        serial_noise_meta[k] = v.tolist() if isinstance(v, np.ndarray) else v
    t_mat = artifact.meta.get("transition_matrix")
    cell_meta = {
        "cell_id": cell_id,
        **cell_meta_cols,
        "eta_hat": float(artifact.estimated_noise_rate),
        "eta_true": float(np.mean(artifact.is_noisy)),
        "timings": timings,
        "noise_meta": serial_noise_meta,
        "transition_matrix": t_mat.tolist() if isinstance(t_mat, np.ndarray) else t_mat,
        "confident_joint": cj_mat.tolist(),
        "router_thresholds": router_thresholds,
    }

    return CellResult(
        cell_id=cell_id,
        method_metrics=method_df,
        spearman=spearman_df,
        routing=routing_df,
        budget_curves=budget_df,
        cell_meta=cell_meta,
        default_grid_row=default_grid_row,
    )
