"""WP3 acceptance tests: end-to-end E1-E3b with mock provider, schema checks, and 0-call cache reuse."""

from __future__ import annotations

from pathlib import Path
import pytest

from benchmarks.run_grid import load_grid_config
from benchmarks.run_llm_eval import run_llm_evaluation
from benchmarks.runner.grid import run_grid


def test_wp3_full_llm_eval_pipeline_and_second_run_all_cache_hits(tmp_path: Path):
    cfg_path = Path("configs/grid_smoke.yaml")
    cfg = load_grid_config(cfg_path)
    grid_dir = tmp_path / "grid"
    llm_dir = tmp_path / "llm"

    # Run WP2 smoke grid first so routing_results.csv exists for E2
    run_grid(cfg, grid_dir, config_path=cfg_path, provider_override="synthetic")

    # 1st WP3 run across the 3-cell tiny config (symmetric, asymmetric, idn @ seed 42)
    res1 = run_llm_evaluation(
        cfg,
        grid_dir=grid_dir,
        output_dir=llm_dir,
        provider="mock",
        provider_override="synthetic",
    )

    for fname in (
        "llm_clean_test.csv",
        "llm_routing_summary.csv",
        "llm_relabel_comparison.csv",
        "llm_budget_curves.csv",
        "llm_usage.json",
    ):
        assert (llm_dir / fname).exists(), f"Missing WP3 output {fname}"

    e1 = res1["e1"]
    assert set(e1["protocol"]) == {"zero_shot", "reference_assisted"}
    assert {"accuracy", "parse_error_rate", "mean_confidence", "confusion_matrix"}.issubset(e1.columns)

    e3 = res1["e3"]
    assert not e3.empty
    for col in (
        "router_mode",
        "strategy",
        "n_routed",
        "acc_llm",
        "acc_ensemble_excl",
        "acc_ensemble_incl",
        "harm_llm",
        "harm_ensemble_excl",
        "coverage",
        "mcnemar_p_vs_excl",
    ):
        assert col in e3.columns
    # Verify harm_ensemble_excl == 1.0 whenever clean samples were routed
    clean_nonempty = e3[e3["n_routed_clean"] > 0]
    if not clean_nonempty.empty:
        assert (clean_nonempty["harm_ensemble_excl"] == 1.0).all()

    e3b = res1["e3b"]
    assert set(e3b["llm_confirmed_policy"]) == {"demote", "ignore"}
    assert set(e3b["mode"]) == {"oracle_relabel", "ensemble_argmax_relabel", "llm_relabel"}
    assert set(e3b["budget"]) == {0.0, 0.01, 0.02}

    assert res1["usage"]["calls"] > 0

    # 2nd WP3 run: must make ZERO provider calls (all cache hits)
    res2 = run_llm_evaluation(
        cfg,
        grid_dir=grid_dir,
        output_dir=llm_dir,
        provider="mock",
        provider_override="synthetic",
    )
    assert res2["usage"]["calls"] == 0
    assert res2["usage"]["planned_uncached_calls"] == 0
    assert res2["usage"]["cache_hits"] > 0


def test_wp3_live_guard_and_max_calls_abort(tmp_path: Path):
    cfg = load_grid_config("configs/grid_smoke.yaml")
    with pytest.raises(ValueError, match="--confirm-live"):
        run_llm_evaluation(
            cfg,
            grid_dir=tmp_path / "grid",
            output_dir=tmp_path / "llm",
            provider="groq",
            confirm_live=False,
            provider_override="synthetic",
        )

    with pytest.raises(SystemExit, match="exceed --max-calls"):
        run_llm_evaluation(
            cfg,
            grid_dir=tmp_path / "grid",
            output_dir=tmp_path / "llm2",
            provider="mock",
            max_calls=1,
            provider_override="synthetic",
        )
