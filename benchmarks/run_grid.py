"""Configuration-driven benchmark grid runner.

The normal grid is intentionally expressed as data before expensive dataset
loading occurs. ``--smoke-test`` uses a local synthetic artifact, exercising
the complete Phase-3 scoring/evaluation path without downloads or API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

# Permit both ``python -m benchmarks.run_grid`` and the PRD's direct-script
# invocation from the repository root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datadoctor.detectors.v1_self_conf import compute_v1_scores
from datadoctor.detectors.v2_knn import compute_v2_scores
from datadoctor.detectors.v3_cross_probe import compute_v3_scores
from datadoctor.detectors.oof_probe import compute_oof_probabilities
from datadoctor.evaluation.budget_curve import review_recovery_bounds
from datadoctor.evaluation.metrics import (
    compute_spearman_correlations,
    evaluate_detection_metrics,
)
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
    """Expand every configured dataset/noise/rate/seed cell deterministically."""
    rows: List[Dict[str, Any]] = []
    for dataset_name, dataset in config["datasets"].items():
        for noise_type in config["synthetic_grid"]["noise_types"]:
            for noise_rate in config["synthetic_grid"]["noise_rates"]:
                for seed in config["random_seeds"]:
                    rows.append(
                        {
                            "dataset": dataset_name,
                            "modality": dataset["modality"],
                            "noise_type": noise_type,
                            "noise_rate": float(noise_rate),
                            "seed": int(seed),
                        }
                    )
    return rows


def expand_real_noise_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand the PRD's 3 label sets x 5 CV seeds CIFAR-10N matrix."""
    spec = config.get("real_noise_grid")
    if not spec:
        return []
    return [
        {
            "dataset": str(spec["dataset"]),
            "modality": "vision",
            "label_type": str(label_type),
            "seed": int(seed),
            "benchmark_kind": "real_noise",
        }
        for label_type in spec["label_sets"]
        for seed in spec["cv_seeds"]
    ]


def _normalise(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def _synthetic_artifact(seed: int, n_train: int = 120, n_test: int = 60) -> DatasetArtifact:
    rng = np.random.default_rng(seed)
    n_classes, dim = 3, 12
    labels = np.arange(n_train + n_test, dtype=np.int64) % n_classes
    centres = _normalise(rng.standard_normal((n_classes, dim)).astype(np.float32))
    emb_a = _normalise(centres[labels] + 0.20 * rng.standard_normal((labels.size, dim))).astype(np.float32)
    emb_b = _normalise(centres[labels] + 0.28 * rng.standard_normal((labels.size, dim))).astype(np.float32)
    emb_c = _normalise(rng.standard_normal((labels.size, dim))).astype(np.float32)
    split = np.array(["train"] * n_train + ["test"] * n_test)
    return DatasetArtifact(
        dataset_name="smoke_ag_news",
        modality="text",
        sample_ids=np.arange(labels.size),
        split=split,
        raw_references=[f"synthetic sample {i}" for i in range(labels.size)],
        sha1_hashes=np.array([f"smoke-{i}" for i in range(labels.size)], dtype="<U40"),
        class_names=["c0", "c1", "c2"],
        given_labels=labels.copy(),
        true_labels=labels.copy(),
        is_noisy=np.zeros(n_train, dtype=bool),
        embeddings={"A": emb_a, "B": emb_b, "C": emb_c},
    )


def _surrogate_oof_probs(embeddings: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Fast leave-one-out centroid probabilities used only by the offline smoke test."""
    probs = np.empty((len(labels), n_classes), dtype=np.float32)
    for i, vector in enumerate(embeddings):
        centroids = []
        for cls in range(n_classes):
            members = embeddings[(labels == cls) & (np.arange(len(labels)) != i)]
            centroids.append(members.mean(axis=0) if len(members) else np.zeros(embeddings.shape[1]))
        logits = np.asarray(centroids) @ vector
        logits -= logits.max()
        probs[i] = np.exp(logits) / np.exp(logits).sum()
    return probs


def _run_smoke_cell(cell: Dict[str, Any], kappa: int) -> Dict[str, Any]:
    artifact = _synthetic_artifact(cell["seed"])
    inject_noise_into_artifact(artifact, cell["noise_type"], cell["noise_rate"], cell["seed"])
    train = artifact.train_mask
    labels = artifact.given_labels[train]
    artifact.oof_probs["A"] = _surrogate_oof_probs(artifact.embeddings["A"][train], labels, 3)
    artifact.oof_probs["B"] = _surrogate_oof_probs(artifact.embeddings["B"][train], labels, 3)
    artifact.view_scores["v1"] = compute_v1_scores(artifact)
    artifact.view_scores["v2"] = compute_v2_scores(artifact, "A", k=10)
    artifact.view_scores["v2_B"] = compute_v2_scores(artifact, "B", k=10)
    artifact.view_scores["v3"] = compute_v3_scores(artifact)
    compute_rrf_fusion(artifact, kappa=kappa)
    metrics = evaluate_detection_metrics(artifact.fused_score, artifact.is_noisy)
    bounds = review_recovery_bounds(artifact.fused_rank.argsort(), artifact.is_noisy)
    row: Dict[str, Any] = {**cell, **metrics}
    row["R_at_5pct"] = bounds[0.05]["R(b)"]
    row["random_bound_5pct"] = bounds[0.05]["random_bound"]
    row["oracle_bound_5pct"] = bounds[0.05]["oracle_bound"]
    correlations = compute_spearman_correlations(artifact.view_scores, artifact.is_noisy)
    row.update({f"rho_clean_{key}": value for key, value in correlations["clean"].items()})
    row.update({f"rho_noisy_{key}": value for key, value in correlations["noisy"].items()})
    return row


def run_smoke_grid(config: Dict[str, Any], output_dir: str | Path) -> pd.DataFrame:
    """Run one local cell per noise type and write Phase-3 report CSVs."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cells = expand_synthetic_grid(config)
    selected = []
    seen = set()
    for cell in cells:
        key = cell["noise_type"]
        if key not in seen:
            seen.add(key)
            selected.append(cell)
    kappa = int(config["detectors"]["rrf_k_default"])
    results = pd.DataFrame([_run_smoke_cell(cell, kappa) for cell in selected])
    results.to_csv(output / "grid_results.csv", index=False)
    correlation_columns = [column for column in results if column.startswith("rho_")]
    results[["dataset", "noise_type", "noise_rate", "seed", *correlation_columns]].to_csv(
        output / "spearman_correlations.csv", index=False
    )
    return results


def _cache_path(artifact: DatasetArtifact, backbone_id: str, cache_dir: Path) -> Path:
    """Stable cache name derived from content hashes, never from a noise seed."""
    digest = hashlib.sha1("|".join(artifact.sha1_hashes.tolist()).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{artifact.dataset_name}_{digest}_{backbone_id}.npy"


def _attach_benchmark_embeddings(
    artifact: DatasetArtifact, dataset_config: Dict[str, Any], cache_dir: Path, images: Optional[np.ndarray] = None
) -> None:
    """Extract/cached A/B embeddings and C only when IDN requests it."""
    modality = artifact.modality
    if modality == "text":
        from datadoctor.extractors.text import extract_text_embeddings

        extractor, inputs = extract_text_embeddings, artifact.raw_references
    elif modality == "vision":
        if images is None:
            raise ValueError("Vision benchmark execution requires image tensors from the dataset loader.")
        from datadoctor.extractors.vision import extract_vision_embeddings

        extractor, inputs = extract_vision_embeddings, images
    else:  # pragma: no cover - DatasetArtifact validates supported modalities
        raise ValueError(f"Unsupported modality: {modality}")
    for role in ("A", "B", "C"):
        backbone = dataset_config[f"backbone_{role}"]
        artifact.embeddings[role] = extractor(inputs, backbone, cache_path=_cache_path(artifact, backbone, cache_dir))


def _prepare_scores(artifact: DatasetArtifact, kappa: int, seed: int) -> None:
    """Compute all train-local detector views and fusion for one benchmark cell."""
    train = artifact.train_mask
    labels = artifact.given_labels[train]
    n_classes = len(artifact.class_names)
    artifact.oof_probs["A"] = compute_oof_probabilities(
        artifact.embeddings["A"][train], labels, n_classes, seed=seed
    )
    artifact.oof_probs["B"] = compute_oof_probabilities(
        artifact.embeddings["B"][train], labels, n_classes, seed=seed
    )
    artifact.view_scores["v1"] = compute_v1_scores(artifact)
    artifact.view_scores["v2"] = compute_v2_scores(artifact, "A")
    artifact.view_scores["v2_B"] = compute_v2_scores(artifact, "B")
    artifact.view_scores["v3"] = compute_v3_scores(artifact)
    compute_rrf_fusion(artifact, kappa=kappa)


def _full_cell(
    cell: Dict[str, Any], config: Dict[str, Any], cache_dir: Path, data_root: Path
) -> Dict[str, Any]:
    """Execute one synthetic or real-noise cell without ever corrupting test rows."""
    dataset_name = cell["dataset"]
    dataset_config = config["datasets"]["cifar10" if dataset_name == "cifar10n" else dataset_name]
    images: Optional[np.ndarray] = None
    if dataset_name == "ag_news":
        from datadoctor.io.loaders import load_ag_news

        artifact = load_ag_news(subsample_train=dataset_config["subsample_train"], seed=cell["seed"])
    elif dataset_name in {"cifar10", "cifar10n"}:
        from datadoctor.io.cifar10n import load_cifar10
        from torchvision.datasets import CIFAR10

        artifact = load_cifar10(root=data_root, label_type=cell.get("label_type", "clean"))
        train_images = CIFAR10(root=str(data_root), train=True, download=True).data
        test_images = CIFAR10(root=str(data_root), train=False, download=True).data
        images = np.concatenate((train_images, test_images), axis=0)
    else:
        raise ValueError(f"Unsupported configured dataset {dataset_name!r}.")
    _attach_benchmark_embeddings(artifact, dataset_config, cache_dir, images)
    if "noise_type" in cell:
        inject_noise_into_artifact(artifact, cell["noise_type"], cell["noise_rate"], seed=cell["seed"])
    _prepare_scores(artifact, int(config["detectors"]["rrf_k_default"]), cell["seed"])
    if artifact.is_noisy is None:
        raise ValueError("Benchmark cells require a train-local is_noisy mask.")
    row: Dict[str, Any] = {**cell, **evaluate_detection_metrics(artifact.fused_score, artifact.is_noisy, artifact.estimated_noise_rate)}
    bounds = review_recovery_bounds(artifact.fused_rank.argsort(), artifact.is_noisy)
    row.update({"R_at_5pct": bounds[0.05]["R(b)"], "random_bound_5pct": bounds[0.05]["random_bound"], "oracle_bound_5pct": bounds[0.05]["oracle_bound"]})
    correlations = compute_spearman_correlations(artifact.view_scores, artifact.is_noisy)
    row.update({f"rho_clean_{key}": value for key, value in correlations["clean"].items()})
    row.update({f"rho_noisy_{key}": value for key, value in correlations["noisy"].items()})
    return row


def run_full_grid(
    config: Dict[str, Any], output_dir: str | Path, *, data_root: str | Path = "data",
    datasets: Optional[Sequence[str]] = None, max_cells: Optional[int] = None,
) -> pd.DataFrame:
    """Run/resume the configured synthetic grid and persist each completed cell.

    A full run can be expensive. ``datasets`` and ``max_cells`` provide an
    explicit, reproducible way to stage it; caches are keyed by clean dataset
    content and backbone, so they are shared safely across noise seeds.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "grid_results.csv"
    existing = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    if not existing.empty and "cell_key" not in existing:
        raise ValueError(
            f"{csv_path} contains smoke-test results. Use a separate output directory for --full."
        )
    available = set(config["datasets"]) | {"cifar10n"}
    allowed = set(datasets) if datasets else available
    unknown = allowed - available
    if unknown:
        raise ValueError(f"Unknown datasets requested: {sorted(unknown)}")
    cells = [cell for cell in expand_synthetic_grid(config) if cell["dataset"] in allowed]
    cells.extend(cell for cell in expand_real_noise_grid(config) if cell["dataset"] in allowed)
    if max_cells is not None:
        cells = cells[:max(0, int(max_cells))]
    cache_dir = output / ".embedding_cache"
    complete_keys = set(existing.get("cell_key", pd.Series(dtype=str)).dropna().astype(str))
    rows = existing.to_dict("records")
    for cell in cells:
        key = json.dumps(cell, sort_keys=True)
        if key in complete_keys:
            continue
        row = _full_cell(cell, config, cache_dir, Path(data_root))
        row["cell_key"] = key
        rows.append(row)
        complete_keys.add(key)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    result = pd.DataFrame(rows)
    if not result.empty:
        correlation_columns = [column for column in result if column.startswith("rho_")]
        columns = [column for column in ("dataset", "benchmark_kind", "label_type", "noise_type", "noise_rate", "seed", *correlation_columns) if column in result]
        result[columns].to_csv(output / "spearman_correlations.csv", index=False)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DataDoctor's config-driven benchmark grid.")
    parser.add_argument("--config", default="configs/grid.yaml")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--smoke-test", action="store_true", help="Run the offline Phase-3 synthetic smoke grid.")
    parser.add_argument("--full", action="store_true", help="Run the configured benchmark grid (downloads models/data as needed).")
    parser.add_argument("--datasets", nargs="*", help="Optional configured dataset subset for --full.")
    parser.add_argument("--max-cells", type=int, help="Optional cap for a staged --full run.")
    parser.add_argument("--data-root", default="data", help="Local CIFAR data directory for --full.")
    args = parser.parse_args(argv)
    config = load_grid_config(args.config)
    if args.smoke_test == args.full:
        raise SystemExit("Choose exactly one of --smoke-test or --full.")
    if args.smoke_test:
        result = run_smoke_grid(config, args.output_dir)
        print(f"Wrote {len(result)} smoke-grid rows to {Path(args.output_dir) / 'grid_results.csv'}")
    else:
        result = run_full_grid(config, args.output_dir, data_root=args.data_root, datasets=args.datasets, max_cells=args.max_cells)
        print(f"Wrote/resumed {len(result)} full-grid rows in {Path(args.output_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
