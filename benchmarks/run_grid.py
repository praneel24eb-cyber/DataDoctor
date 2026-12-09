"""Thin CLI wrapper and compatibility helpers for DataDoctor's benchmark grid runner."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.runner.grid import (
    expand_cells,
    expand_real_noise_cells,
    expand_synthetic_cells,
    run_grid,
)
from benchmarks.runner.providers import SyntheticProvider
from datadoctor.baselines.cleanlab_wrap import estimate_confident_joint_and_noise_rate
from datadoctor.detectors.oof_probe import compute_oof_probabilities
from datadoctor.detectors.v1_self_conf import compute_v1_scores
from datadoctor.detectors.v2_knn import compute_v2_scores
from datadoctor.detectors.v3_cross_probe import compute_v3_scores
from datadoctor.evaluation.budget_curve import review_recovery_bounds
from datadoctor.evaluation.metrics import compute_spearman_correlations, evaluate_detection_metrics
from datadoctor.fusion.rrf import compute_rrf_fusion
from datadoctor.noise.injectors import inject_noise_into_artifact
from datadoctor.schema import DatasetArtifact


def load_grid_config(path: str | Path) -> Dict[str, Any]:
    """Load and minimally validate the YAML benchmark specification."""
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    required = {"datasets", "random_seeds", "synthetic_grid", "detectors", "budget_curve"}
    missing = required - set(config or {})
    if missing:
        raise ValueError(f"grid configuration is missing: {sorted(missing)}")
    return config


def expand_synthetic_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    return expand_synthetic_cells(config)


def expand_real_noise_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    return expand_real_noise_cells(config)


def _cache_path(
    artifact: DatasetArtifact, backbone_id: str, cache_dir: Path, fit_scope: Optional[str] = None
) -> Path:
    digest = hashlib.sha1("|".join(artifact.sha1_hashes.tolist()).encode("utf-8")).hexdigest()[:16]
    suffix = f"_{fit_scope}" if fit_scope else ""
    return cache_dir / f"{artifact.dataset_name}_{digest}_{backbone_id}{suffix}.npy"


def _attach_benchmark_embeddings(
    artifact: DatasetArtifact,
    dataset_config: Dict[str, Any],
    cache_dir: Path,
    images: Optional[np.ndarray] = None,
    noise_type: Optional[str] = None,
) -> None:
    """Extract/cache A/B embeddings and C strictly when IDN requests it."""
    modality = artifact.modality
    roles = ("A", "B", "C") if noise_type == "idn" else ("A", "B")
    if modality == "text":
        from datadoctor.extractors.text import extract_text_embeddings

        for role in roles:
            backbone = dataset_config[f"backbone_{role}"]
            if backbone == "tfidf_svd384":
                artifact.embeddings[role] = extract_text_embeddings(
                    artifact.raw_references,
                    backbone,
                    cache_path=_cache_path(artifact, backbone, cache_dir, fit_scope="fit=train"),
                    fit_mask=artifact.train_mask,
                )
            else:
                artifact.embeddings[role] = extract_text_embeddings(
                    artifact.raw_references,
                    backbone,
                    cache_path=_cache_path(artifact, backbone, cache_dir),
                )
    elif modality == "vision":
        if images is None:
            raise ValueError("Vision benchmark execution requires image tensors from the dataset loader.")
        from datadoctor.extractors.vision import extract_vision_embeddings

        for role in roles:
            backbone = dataset_config[f"backbone_{role}"]
            artifact.embeddings[role] = extract_vision_embeddings(
                images, backbone, cache_path=_cache_path(artifact, backbone, cache_dir)
            )
    else:  # pragma: no cover
        raise ValueError(f"Unsupported modality: {modality}")


def _prepare_scores(artifact: DatasetArtifact, kappa: int, seed: int) -> None:
    """Compute all train-local detector views, Confident Joint eta_hat, and fusion."""
    train = artifact.train_mask
    labels = artifact.given_labels[train]
    n_classes = len(artifact.class_names)
    artifact.oof_probs["A"] = compute_oof_probabilities(
        artifact.embeddings["A"][train], labels, n_classes, seed=seed
    )
    cj_mat, eta_hat = estimate_confident_joint_and_noise_rate(labels, artifact.oof_probs["A"])
    artifact.estimated_noise_rate = float(eta_hat)
    artifact.meta["confident_joint"] = cj_mat
    artifact.oof_probs["B"] = compute_oof_probabilities(
        artifact.embeddings["B"][train], labels, n_classes, seed=seed
    )
    artifact.view_scores["v1"] = compute_v1_scores(artifact)
    artifact.view_scores["v2"] = compute_v2_scores(artifact, "A")
    artifact.view_scores["v2_B"] = compute_v2_scores(artifact, "B")
    artifact.view_scores["v3"] = compute_v3_scores(artifact)
    compute_rrf_fusion(artifact, kappa=kappa)
    artifact.validate("scored")


def _run_smoke_cell(cell: Dict[str, Any], kappa: int) -> Dict[str, Any]:
    """Run one synthetic cell using the real OOF engine and Confident Joint estimator."""
    provider = SyntheticProvider(
        cell.get("dataset", "smoke_text"),
        {"modality": "text", "subsample_train": 180, "n_test": 60, "n_classes": 4, "dim": 20, "overlap_sigma": 0.70},
    )
    artifact = provider.load(cell, Path(".cache"))
    inject_noise_into_artifact(artifact, cell["noise_type"], cell["noise_rate"], seed=cell["seed"])
    _prepare_scores(artifact, kappa=kappa, seed=cell["seed"])
    eta_true = float(np.mean(artifact.is_noisy))
    metrics = evaluate_detection_metrics(
        artifact.fused_score,
        artifact.is_noisy,
        estimated_noise_rate=artifact.estimated_noise_rate,
        true_noise_rate=eta_true,
    )
    bounds = review_recovery_bounds(artifact.fused_rank.argsort(), artifact.is_noisy)
    correlations = compute_spearman_correlations(artifact.view_scores, artifact.is_noisy)
    row: Dict[str, Any] = {
        **cell,
        **metrics,
        "eta_hat": float(artifact.estimated_noise_rate),
        "eta_true": eta_true,
        "eta_abs_error": abs(float(artifact.estimated_noise_rate) - eta_true),
        "R_at_5pct": bounds[0.05]["R(b)"],
        "random_bound_5pct": bounds[0.05]["random_bound"],
        "oracle_bound_5pct": bounds[0.05]["oracle_bound"],
    }
    row.update({f"rho_clean_{k}": v for k, v in correlations["clean"].items()})
    row.update({f"rho_noisy_{k}": v for k, v in correlations["noisy"].items()})
    return row


def run_smoke_grid(config: Dict[str, Any], output_dir: str | Path) -> pd.DataFrame:
    """Alias running the real runner with configs/grid_smoke.yaml and SyntheticProvider."""
    smoke_cfg_path = Path(__file__).resolve().parents[1] / "configs" / "grid_smoke.yaml"
    smoke_cfg = load_grid_config(smoke_cfg_path) if smoke_cfg_path.exists() else config
    outputs = run_grid(
        smoke_cfg,
        output_dir,
        config_path=smoke_cfg_path if smoke_cfg_path.exists() else None,
        provider_override="synthetic",
        cli_args={"smoke_test": True},
    )
    return outputs.get("grid_results", pd.DataFrame())


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DataDoctor's config-driven benchmark grid.")
    parser.add_argument("--config", default="configs/grid.yaml")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Alias for --config configs/grid_smoke.yaml --provider synthetic.",
    )
    parser.add_argument("--full", action="store_true", help="Compatibility flag (default mode runs configured grid).")
    parser.add_argument("--provider", choices=["auto", "synthetic"], default="auto")
    parser.add_argument("--datasets", nargs="*", help="Optional configured dataset subset.")
    parser.add_argument("--only-cells", help="Optional key=value filter, e.g. 'noise_type=idn,noise_rate=0.2'.")
    parser.add_argument("--max-cells", type=int, help="Optional cap on expanded cells (useful for staged/resume runs).")
    parser.add_argument("--data-root", default="data", help="Local CIFAR data directory.")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    provider_override = None if args.provider == "auto" else args.provider
    if args.smoke_test:
        smoke_cfg = Path(__file__).resolve().parents[1] / "configs" / "grid_smoke.yaml"
        if smoke_cfg.exists() and args.config == "configs/grid.yaml":
            config_path = smoke_cfg
        provider_override = "synthetic"

    config = load_grid_config(config_path)
    outputs = run_grid(
        config,
        args.output_dir,
        config_path=config_path,
        provider_override=provider_override,
        data_root=args.data_root,
        datasets=args.datasets,
        only_cells=args.only_cells,
        max_cells=args.max_cells,
        cli_args=vars(args),
    )
    n_method = len(outputs.get("method_results", pd.DataFrame()))
    n_grid = len(outputs.get("grid_results", pd.DataFrame()))
    print(f"Completed grid in {Path(args.output_dir)}: {n_grid} cell(s), {n_method} method row(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
