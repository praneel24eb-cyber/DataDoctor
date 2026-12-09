from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from benchmarks.aggregate import aggregate, exact_sign_flip_p, _holm, _ci
from benchmarks.make_figures import make_all_figures
from benchmarks.runner.grid import run_grid
from datadoctor.evaluation.bootstrap import paired_wilcoxon_test


def _tiny_config():
    return {
        "random_seeds": [42],
        "datasets": {"tiny": {"modality": "text", "subsample_train": 80, "n_test": 24, "n_classes": 4, "dim": 12, "overlap_sigma": .9, "data_seed": 7, "backbone_A": "synth_a", "backbone_B": "synth_b", "backbone_C": "synth_c"}},
        "synthetic_grid": {"noise_types": ["symmetric"], "noise_rates": [.2]},
        "detectors": {"knn_k_default": 5, "knn_k_ablations": [5], "rrf_k_default": 60, "rrf_k_ablations": [60]},
        "budget_curve": {"budgets": [.05], "repair_modes": ["oracle_relabel", "remove", "ensemble_argmax_relabel"]},
    }


def test_integration_grid_aggregate_and_report_tables(tmp_path):
    run_grid(_tiny_config(), tmp_path, provider_override="synthetic")
    frames = aggregate(tmp_path)
    assert not frames["summary"].empty
    assert (tmp_path / "stats" / "paired_vs_datadoctor.csv").exists()
    assert (tmp_path / "stats" / "tables" / "main_results.md").exists()
    assert (tmp_path / "run_manifest.json").exists()
    figures = make_all_figures(tmp_path, tmp_path / "figures")
    expected = {f"{stem}.{ext}" for stem in ("detection_auroc", "detection_auprc", "fusion_ablation", "sensitivity_k",
        "sensitivity_kappa", "routing_precision", "routing_buckets", "budget_curves", "eta_calibration",
        "view_independence_tiny_clean", "view_independence_tiny_noisy") for ext in ("png", "pdf")}
    assert {path.name for path in figures} == expected
    assert all(path.exists() for path in figures)


def test_exact_sign_flip_resolution_and_wilcoxon_nonzero_count():
    assert exact_sign_flip_p(np.ones(5)) == .0625
    assert exact_sign_flip_p(np.ones(10)) == 2 / 1024
    statistic, p, n = paired_wilcoxon_test(np.array([3., 4., 5.]), np.array([1., 2., 3.]))
    assert statistic == 0 and p > 0 and n == 3
    mean, low, high, count = _ci(np.array([1., 2., 3.]))
    assert mean == 2 and count == 3 and low < mean < high
    adjusted = _holm(pd.Series([.01, .04, .03])).tolist()
    assert np.allclose(adjusted, [.03, .06, .06])


def test_pooled_comparison_uses_seed_as_independent_unit(tmp_path):
    rows = []
    for seed in range(5):
        for noise in ("symmetric", "asymmetric"):
            for method, score in (("rrf_v1_v2_v3", .8), ("v1", .7)):
                rows.append({"dataset": "d", "benchmark_kind": "synthetic", "noise_type": noise,
                    "noise_rate": .2, "label_type": "synthetic", "method": method, "k": 15, "kappa": 60,
                    "seed": seed, "auroc": score, "auprc": score, "precision_at_5pct": score,
                    "recall_at_5pct": score, "f1_at_estimated_noise_rate": score})
    pd.DataFrame(rows).to_csv(tmp_path / "method_results.csv", index=False)
    aggregate(tmp_path)
    paired = pd.read_csv(tmp_path / "stats" / "paired_vs_datadoctor.csv")
    row = paired[(paired.method == "v1") & (paired.metric == "auroc")].iloc[0]
    assert row.n_independent_units == 5 and row.n_conditions == 2 and row.p_exact_sign_flip == .0625
    condition = pd.read_csv(tmp_path / "stats" / "paired_by_condition.csv")
    assert "p_exact_sign_flip" not in condition.columns


def test_grid_resume_and_deterministic_results(tmp_path):
    config = _tiny_config()
    a, b = tmp_path / "a", tmp_path / "b"
    run_grid(config, a, provider_override="synthetic")
    done = next((a / "cells").glob("*/DONE"))
    mtime = done.stat().st_mtime_ns
    run_grid(config, a, provider_override="synthetic")
    assert done.stat().st_mtime_ns == mtime
    run_grid(config, b, provider_override="synthetic")
    left, right = pd.read_csv(a / "method_results.csv"), pd.read_csv(b / "method_results.csv")
    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-9, atol=1e-9)


def test_detection_isolation_from_test_labels(tmp_path):
    config = _tiny_config()
    first, second = tmp_path / "first", tmp_path / "second"
    run_grid(config, first, provider_override="synthetic")
    config2 = _tiny_config()
    config2["datasets"]["tiny"]["test_label_mutation"] = True
    run_grid(config2, second, provider_override="synthetic")
    a = pd.read_csv(first / "method_results.csv")
    b = pd.read_csv(second / "method_results.csv")
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-9)
