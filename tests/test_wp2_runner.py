"""WP2 tests for the central benchmark runner, ablations, providers, and resume."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest

from benchmarks.run_grid import load_grid_config, main as run_grid_main
from benchmarks.runner.grid import expand_cells, run_grid
from benchmarks.runner.io import make_cell_id
from benchmarks.runner.methods import ALL_METHOD_IDS, expected_method_rows_per_cell
from benchmarks.runner.providers import SyntheticProvider
from datadoctor.detectors.oof_probe import compute_oof_probabilities
from datadoctor.detectors.v2_knn import build_knn_index
from datadoctor.evaluation.budget_curve import evaluate_review_budget_curve
from datadoctor.fusion.rrf import compute_rrf_fusion
from datadoctor.noise.injectors import inject_noise_into_artifact


def test_wp2_synthetic_provider_fixture_has_overlapping_classes_and_exact_noise():
    cfg = load_grid_config("configs/grid_smoke.yaml")
    ds_cfg = cfg["datasets"]["smoke_text"]
    provider = SyntheticProvider("smoke_text", ds_cfg)

    art = provider.load({"noise_type": "symmetric", "noise_rate": 0.20, "seed": 42}, Path(".cache"))
    t_mask = art.train_mask
    emb_a_train = art.embeddings["A"][t_mask]
    clean_labels = art.true_labels[t_mask]
    n_classes = len(art.class_names)

    # 1. Clean 5-fold linear probe accuracy is < 1.0 (non-trivial overlapping classes)
    clean_oof = compute_oof_probabilities(emb_a_train, clean_labels, num_classes=n_classes, n_folds=5, seed=42)
    clean_acc = float(np.mean(clean_oof.argmax(axis=1) == clean_labels))
    assert clean_acc < 1.0, f"Synthetic fixture is trivially separable (clean acc={clean_acc})"

    # 2. Some clean samples have a nearest neighbour of a different clean class
    knn = build_knn_index(emb_a_train, art.sha1_hashes[t_mask], k_max=5)
    top1_same = clean_labels[knn.indices[:, 0]] == clean_labels
    assert not np.all(top1_same), "Synthetic fixture has zero overlapping nearest neighbours"

    # 3. Noise injection flips exact integer count per class
    inject_noise_into_artifact(art, "symmetric", 0.20, seed=42)
    expected_flips = sum(int(round(0.20 * int(np.sum(clean_labels == c)))) for c in range(n_classes))
    assert int(art.is_noisy.sum()) == expected_flips


def test_wp2_full_config_expands_to_210_cells_with_10_seeds():
    cfg = load_grid_config("configs/grid.yaml")
    cells = expand_cells(cfg)
    # 90 AG News + 90 CIFAR-10 + 30 CIFAR-10N = 210 cells
    assert len(cells) == 210
    ag_cells = expand_cells(cfg, datasets=["ag_news"])
    assert len(ag_cells) == 90
    filtered = expand_cells(cfg, only_cells="noise_type=idn,noise_rate=0.2", max_cells=3)
    assert len(filtered) == 3
    assert all(c["noise_type"] == "idn" and c["noise_rate"] == pytest.approx(0.20) for c in filtered)


def test_wp2_smoke_runner_outputs_row_counts_bounds_determinism_and_b1_fix(tmp_path: Path):
    cfg_path = Path("configs/grid_smoke.yaml")
    cfg = load_grid_config(cfg_path)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    res1 = run_grid(cfg, out1, config_path=cfg_path, provider_override="synthetic")
    res2 = run_grid(cfg, out2, config_path=cfg_path, provider_override="synthetic")

    for fname in (
        "method_results.csv",
        "routing_results.csv",
        "budget_curves.csv",
        "spearman.csv",
        "grid_results.csv",
        "run_manifest.json",
    ):
        assert (out1 / fname).exists(), f"Missing output {fname}"

    mdf = res1["method_results"]
    n_cells = len(expand_cells(cfg))
    assert len(mdf) == n_cells * expected_method_rows_per_cell(cfg)
    assert set(ALL_METHOD_IDS).issubset(set(mdf["method"].unique()))

    # Bounds check
    for col in ("auroc", "auprc", "precision_at_5pct", "recall_at_5pct", "f1_at_estimated_noise_rate", "f1_at_true_noise_rate"):
        vals = mdf[col].to_numpy(dtype=float)
        assert np.all(np.isfinite(vals))
        assert np.all((vals >= 0.0) & (vals <= 1.0))

    # B1 regression check: eta_hat is actually computed from Confident Joint (not frozen at 0.10)
    assert not np.allclose(mdf["eta_hat"].to_numpy(), 0.10)

    # Determinism check
    mdf2 = res2["method_results"]
    num_cols = mdf.select_dtypes(include=[np.number]).columns
    assert np.allclose(mdf[num_cols].to_numpy(), mdf2[num_cols].to_numpy(), atol=1e-9, equal_nan=True)


def test_wp2_shared_embedding_cache_across_output_dirs_skips_extraction(tmp_path: Path, monkeypatch):
    import json

    cfg_path = Path("configs/grid_smoke.yaml")
    cfg = load_grid_config(cfg_path)
    cache_dir = tmp_path / "shared_embeddings"
    calls = []
    original = SyntheticProvider._extract_synthetic_embedding

    def counting_extractor(self, *args, **kwargs):
        calls.append(args[0])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SyntheticProvider, "_extract_synthetic_embedding", counting_extractor)
    first_dir = tmp_path / "first_output"
    second_dir = tmp_path / "second_output"

    run_grid(cfg, first_dir, config_path=cfg_path, provider_override="synthetic", cache_dir=cache_dir)
    assert sorted(calls) == ["A", "B", "C"]
    first_manifest = json.loads((first_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert first_manifest["embedding_cache_dir"] == str(cache_dir.resolve())
    assert all(first_manifest["embedding_cache_stats"][f"synthetic_{r}"] == {"hits": 0, "misses": 1} for r in "ABC")

    calls.clear()
    run_grid(cfg, second_dir, config_path=cfg_path, provider_override="synthetic", cache_dir=cache_dir)
    assert calls == []
    second_manifest = json.loads((second_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert second_manifest["embedding_cache_dir"] == str(cache_dir.resolve())
    assert all(second_manifest["embedding_cache_stats"][f"synthetic_{r}"] == {"hits": 1, "misses": 0} for r in "ABC")


def test_wp2_kill_and_resume_skips_completed_cells_and_matches_uninterrupted(tmp_path: Path, monkeypatch):
    cfg_path = Path("configs/grid_smoke.yaml")
    cfg = load_grid_config(cfg_path)
    cells = expand_cells(cfg)
    first_cell_id = make_cell_id(cells[0])

    # Uninterrupted reference
    ref_dir = tmp_path / "ref"
    ref_res = run_grid(cfg, ref_dir, config_path=cfg_path, provider_override="synthetic")

    # Interrupted run: max_cells=1
    res_dir = tmp_path / "resumed"
    run_grid(cfg, res_dir, config_path=cfg_path, provider_override="synthetic", max_cells=1)
    done_marker = res_dir / "cells" / first_cell_id / "DONE"
    assert done_marker.exists()
    mtime_before = done_marker.stat().st_mtime_ns

    # Count run_cell invocations during resume
    import benchmarks.runner.grid as grid_mod

    orig_run_cell = grid_mod.run_cell
    calls = []

    def counting_run_cell(*args, **kwargs):
        calls.append(kwargs.get("cell_id") or args[-1])
        return orig_run_cell(*args, **kwargs)

    monkeypatch.setattr(grid_mod, "run_cell", counting_run_cell)
    time.sleep(0.02)
    resumed_res = run_grid(cfg, res_dir, config_path=cfg_path, provider_override="synthetic")

    assert done_marker.stat().st_mtime_ns == mtime_before, "First cell DONE marker was overwritten on resume"
    assert first_cell_id not in calls
    assert len(calls) == len(cells) - 1
    assert len(list((res_dir / "manifests").glob("run_*.json"))) == 2

    m_ref = ref_res["method_results"].sort_values(["dataset", "noise_type", "seed", "method", "k", "kappa"]).reset_index(drop=True)
    m_res = resumed_res["method_results"].sort_values(["dataset", "noise_type", "seed", "method", "k", "kappa"]).reset_index(drop=True)
    num_cols = m_ref.select_dtypes(include=[np.number]).columns
    assert np.allclose(m_ref[num_cols].to_numpy(), m_res[num_cols].to_numpy(), atol=1e-9, equal_nan=True)


def test_wp2_rrf_additional_ablations_and_explicit_budget_ranking():
    cfg = load_grid_config("configs/grid_smoke.yaml")
    provider = SyntheticProvider("smoke_text", cfg["datasets"]["smoke_text"])
    art = provider.load({"noise_type": "symmetric", "noise_rate": 0.20, "seed": 42}, Path(".cache"))
    inject_noise_into_artifact(art, "symmetric", 0.20, seed=42)
    t = art.train_mask
    n_train = art.n_train
    art.oof_probs["A"] = np.full((n_train, 4), 0.25, dtype=np.float32)
    art.oof_probs["B"] = np.full((n_train, 4), 0.25, dtype=np.float32)
    rng = np.random.default_rng(0)
    art.view_scores = {
        "v1": rng.random(n_train),
        "v2": rng.random(n_train),
        "v3": rng.random(n_train),
        "v2_B": rng.random(n_train),
    }
    compute_rrf_fusion(art)
    assert {"rrf_v1_v2", "rrf_v2_v3"}.issubset(art.meta["ablations"].keys())

    # Budget curve accepts explicit ranking distinct from fused_score
    alt_scores = rng.random(n_train)
    c_default = evaluate_review_budget_curve(art, budgets=[0.05], modes=["remove"])
    c_alt = evaluate_review_budget_curve(art, budgets=[0.05], modes=["remove"], ranking=alt_scores)
    assert 0.05 in c_default["remove"] and 0.05 in c_alt["remove"]


def test_wp2_cli_smoke_entrypoint(tmp_path: Path):
    out_dir = tmp_path / "cli_smoke"
    rc = run_grid_main(["--smoke-test", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "method_results.csv").exists()
    assert (out_dir / "grid_results.csv").exists()
