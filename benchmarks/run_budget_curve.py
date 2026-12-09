"""Write clean-test repair curves from a fully prepared ``DatasetArtifact``.

The public function deliberately accepts an artifact rather than loading raw
data.  This preserves the package's split-isolation and modularity rules.
The CLI supplies a synthetic smoke artifact for a reproducible no-download
check; production callers prepare their artifact through the benchmark runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable, Sequence

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datadoctor.evaluation.budget_curve import DEFAULT_BUDGETS, evaluate_review_budget_curve
from datadoctor.schema import DatasetArtifact


def write_budget_curve(
    artifact: DatasetArtifact,
    output_csv: str | Path,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    modes: Sequence[str] = ("oracle_relabel", "remove", "ensemble_argmax_relabel"),
    backbone_key: str = "A",
) -> pd.DataFrame:
    """Evaluate and persist one row per repair mode and review budget."""
    curves = evaluate_review_budget_curve(
        artifact, budgets=budgets, modes=modes, backbone_key=backbone_key
    )
    bounds = artifact.meta.get("review_recovery_bounds", {})
    rows = []
    for mode, values in curves.items():
        for budget, accuracy in values.items():
            bound = bounds.get(float(budget), {}) if float(budget) else {}
            rows.append(
                {
                    "dataset": artifact.dataset_name,
                    "mode": mode,
                    "budget": float(budget),
                    "clean_test_accuracy": float(accuracy),
                    "R_b": bound.get("R(b)"),
                    "random_bound": bound.get("random_bound"),
                    "oracle_bound": bound.get("oracle_bound"),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["mode", "budget"]).reset_index(drop=True)
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def _smoke_artifact() -> DatasetArtifact:
    """Build an overlapping-class synthetic fixture scored with the real OOF engine."""
    from benchmarks.runner.providers import SyntheticProvider
    from datadoctor.baselines.cleanlab_wrap import estimate_confident_joint_and_noise_rate
    from datadoctor.detectors.oof_probe import compute_oof_probabilities
    from datadoctor.detectors.v1_self_conf import compute_v1_scores
    from datadoctor.detectors.v2_knn import compute_v2_scores
    from datadoctor.detectors.v3_cross_probe import compute_v3_scores
    from datadoctor.fusion.rrf import compute_rrf_fusion
    from datadoctor.noise.injectors import inject_noise_into_artifact

    provider = SyntheticProvider(
        "smoke_text",
        {"modality": "text", "subsample_train": 180, "n_test": 60, "n_classes": 4, "dim": 24, "overlap_sigma": 0.80},
    )
    artifact = provider.load({"noise_type": "symmetric", "noise_rate": 0.20, "seed": 42}, Path(".cache"))
    inject_noise_into_artifact(artifact, "symmetric", 0.20, seed=42)
    train = artifact.train_mask
    labels = artifact.given_labels[train]
    n_classes = len(artifact.class_names)
    artifact.oof_probs["A"] = compute_oof_probabilities(artifact.embeddings["A"][train], labels, n_classes, seed=42)
    artifact.oof_probs["B"] = compute_oof_probabilities(artifact.embeddings["B"][train], labels, n_classes, seed=42)
    _, eta_hat = estimate_confident_joint_and_noise_rate(labels, artifact.oof_probs["A"])
    artifact.estimated_noise_rate = float(eta_hat)
    artifact.view_scores["v1"] = compute_v1_scores(artifact)
    artifact.view_scores["v2"] = compute_v2_scores(artifact, "A", k=15)
    artifact.view_scores["v2_B"] = compute_v2_scores(artifact, "B", k=15)
    artifact.view_scores["v3"] = compute_v3_scores(artifact)
    compute_rrf_fusion(artifact)
    return artifact


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate DataDoctor review-budget curves.")
    parser.add_argument("--output", default="reports/budget_curves.csv")
    parser.add_argument("--smoke-test", action="store_true", help="Run a local synthetic curve only.")
    args = parser.parse_args(argv)
    if not args.smoke_test:
        raise SystemExit("Use write_budget_curve(artifact, ...) from a prepared benchmark artifact, or pass --smoke-test.")
    frame = write_budget_curve(_smoke_artifact(), args.output, budgets=(0.01, 0.02, 0.05))
    print(f"Wrote {len(frame)} budget-curve rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
