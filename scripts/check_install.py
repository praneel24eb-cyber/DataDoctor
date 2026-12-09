"""Quick offline installation check for the DataDoctor package."""
from __future__ import annotations

import tempfile
from pathlib import Path
import sys

import numpy
import pandas
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.aggregate import exact_sign_flip_p
from benchmarks.runner.grid import run_grid


def main() -> int:
    assert exact_sign_flip_p(numpy.ones(5)) == 0.0625
    config = {
        "random_seeds": [42],
        "datasets": {"install_check": {"modality": "text", "subsample_train": 48, "n_test": 16,
            "n_classes": 4, "dim": 8, "overlap_sigma": 0.8, "data_seed": 42,
            "backbone_A": "synthetic", "backbone_B": "synthetic", "backbone_C": "synthetic"}},
        "synthetic_grid": {"noise_types": ["symmetric"], "noise_rates": [0.2]},
        "detectors": {"knn_k_default": 5, "knn_k_ablations": [5], "rrf_k_default": 60, "rrf_k_ablations": [60]},
        "budget_curve": {"budgets": [0.05], "repair_modes": ["oracle_relabel", "remove", "ensemble_argmax_relabel"]},
    }
    with tempfile.TemporaryDirectory(prefix="datadoctor-check-") as tmp:
        outputs = run_grid(config, Path(tmp) / "smoke", provider_override="synthetic")
        if outputs.get("method_results", pandas.DataFrame()).empty:
            raise RuntimeError("Synthetic smoke run produced no method metrics.")
    print(f"DataDoctor installation check passed (torch {torch.__version__}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
