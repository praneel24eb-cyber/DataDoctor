"""Create compact publication-style figures from benchmark CSV output."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import pandas as pd


def _pyplot(output_dir: str | Path):
    """Load a headless backend suitable for CI, terminals, and Windows servers."""
    destination = Path(output_dir)
    config_dir = destination / ".matplotlib"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config_dir.resolve()))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    return plt


def make_figures(results_csv: str | Path = "reports/grid_results.csv", output_dir: str | Path = "reports/figures") -> list[Path]:
    """Render AUROC/AUPRC and R(b)-bound figures from a grid-results CSV."""
    results = pd.read_csv(results_csv)
    required = {"noise_type", "auroc", "auprc"}
    if missing := required - set(results.columns):
        raise ValueError(f"results CSV is missing columns: {sorted(missing)}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    plt = _pyplot(destination)
    written: list[Path] = []

    summary = results.groupby("noise_type", as_index=False)[["auroc", "auprc"]].mean()
    figure, axis = plt.subplots(figsize=(6, 3.5))
    summary.set_index("noise_type")[["auroc", "auprc"]].plot.bar(ax=axis, ylim=(0, 1))
    axis.set_ylabel("score")
    axis.set_xlabel("noise type")
    axis.legend(title="metric")
    figure.tight_layout()
    path = destination / "detection_metrics.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    written.append(path)

    if {"R_at_5pct", "random_bound_5pct", "oracle_bound_5pct"}.issubset(results.columns):
        figure, axis = plt.subplots(figsize=(6, 3.5))
        curve = results.groupby("noise_type", as_index=False)[
            ["R_at_5pct", "random_bound_5pct", "oracle_bound_5pct"]
        ].mean()
        curve.set_index("noise_type").plot.bar(ax=axis, ylim=(0, 1))
        axis.set_ylabel("error recovery at 5% review")
        axis.set_xlabel("noise type")
        figure.tight_layout()
        path = destination / "review_recovery_bounds.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        written.append(path)
    return written


def make_budget_curve_figure(
    curves_csv: str | Path = "reports/budget_curves.csv", output_dir: str | Path = "reports/figures"
) -> Path:
    """Render clean test-accuracy recovery versus review budget by repair mode."""
    curves = pd.read_csv(curves_csv)
    required = {"mode", "budget", "clean_test_accuracy"}
    if missing := required - set(curves.columns):
        raise ValueError(f"budget curve CSV is missing columns: {sorted(missing)}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    plt = _pyplot(destination)
    figure, axis = plt.subplots(figsize=(6, 3.5))
    for mode, group in curves.groupby("mode"):
        group = group.sort_values("budget")
        axis.plot(group["budget"], group["clean_test_accuracy"], marker="o", label=mode)
    axis.set_xlabel("review budget fraction")
    axis.set_ylabel("clean test accuracy")
    axis.set_ylim(0, 1)
    axis.legend(fontsize=8)
    figure.tight_layout()
    path = destination / "budget_curve_accuracy.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate DataDoctor benchmark figures.")
    parser.add_argument("--results", default="reports/grid_results.csv")
    parser.add_argument("--budget-curves", help="Optional CSV from benchmarks/run_budget_curve.py")
    parser.add_argument("--output-dir", default="reports/figures")
    args = parser.parse_args(argv)
    for path in make_figures(args.results, args.output_dir):
        print(path)
    if args.budget_curves:
        print(make_budget_curve_figure(args.budget_curves, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
