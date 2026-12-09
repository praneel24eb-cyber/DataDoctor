"""Create compact publication-style figures from benchmark CSV output."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import pandas as pd
import numpy as np
from scipy.stats import t as student_t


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


STYLE = {
    "rrf_v1_v2_v3": "#2563eb", "v1": "#16a34a", "v2": "#ea580c", "v3": "#9333ea",
    "cleanlab_cl": "#0891b2", "random": "#6b7280", "deep_knn": "#a16207", "simifeat_r": "#db2777",
}


def make_all_figures(input_dir: str | Path, output_dir: str | Path) -> list[Path]:
    """Render the research figure set from WP2 cell-level CSV outputs."""
    root, dest = Path(input_dir), Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    plt = _pyplot(dest)
    methods = pd.read_csv(root / "method_results.csv")
    default_methods = methods
    if {"k", "kappa"}.issubset(methods.columns):
        selected = methods[(methods.k == 15) & (methods.kappa == 60)]
        if not selected.empty:
            default_methods = selected
    written: list[Path] = []

    def save(fig, name: str):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = dest / f"{name}.{ext}"
            fig.savefig(p, dpi=180 if ext == "png" else None)
            written.append(p)
        plt.close(fig)

    # Facet-by-dataset and noise type, avoiding cross-dataset pooling.
    for metric in ("auroc", "auprc"):
        if metric not in methods: continue
        groups = list(default_methods.groupby(["dataset", "noise_type"], dropna=False))
        fig, axes = plt.subplots(max(1, len(groups)), 1, figsize=(8, max(3, 2.8 * len(groups))), squeeze=False)
        for ax, ((dataset, noise_type), group) in zip(axes[:, 0], groups):
            data = group.groupby(["method", "noise_rate"], as_index=False)[metric].agg(["mean", "std", "count"]).reset_index()
            for method, series in data.groupby("method"):
                series = series.sort_values("noise_rate")
                means = series["mean"].to_numpy(float)
                half = np.where(series["count"].to_numpy() > 1,
                    student_t.ppf(.975, np.maximum(series["count"].to_numpy() - 1, 1)) * series["std"].fillna(0).to_numpy() / np.sqrt(np.maximum(series["count"].to_numpy(), 1)), 0)
                x = series.noise_rate.to_numpy(float)
                ax.plot(x, means, marker="o", label=method, color=STYLE.get(method))
                ax.fill_between(x, means-half, means+half, alpha=.15, color=STYLE.get(method))
            xlabel = "noise rate"
            if str(dataset).lower() == "cifar10" and str(noise_type) == "asymmetric" and {"source_eta", "global_eta"}.issubset(group.columns):
                pairs = group[["noise_rate", "source_eta", "global_eta"]].drop_duplicates().sort_values("noise_rate")
                ax.set_xticks(pairs.noise_rate, [f"{a:.2f}/{b:.2f}" for a, b in zip(pairs.source_eta, pairs.global_eta)])
                xlabel = "source η / global η"
            ax.set(title=f"{dataset} · {noise_type}", xlabel=xlabel, ylabel=metric, ylim=(0, 1))
        if groups: axes[0, 0].legend(fontsize=6, ncol=3)
        save(fig, f"detection_{metric}")

    # Single / pair / triple fusion, plus k and kappa sensitivity.
    fusion = default_methods[default_methods.method.astype(str).str.startswith(("rrf_", "mean_percentile", "v1", "v2", "v3"))]
    fig, ax = plt.subplots(figsize=(8, 4))
    if not fusion.empty:
        default = fusion[fusion.k == 15]
        for name, group in default.groupby("method"):
            ax.plot(group.noise_rate, group.auroc, marker="o", label=name, color=STYLE.get(name))
        ax.set(xlabel="noise rate", ylabel="AUROC", ylim=(0, 1))
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7, ncol=3)
    save(fig, "fusion_ablation")

    for param in ("k", "kappa"):
        fig, ax = plt.subplots(figsize=(7, 4))
        if param == "kappa":
            subset = methods[methods.method == "rrf_v1_v2_v3"]
        else:
            subset = methods[methods.method.isin(["v2", "rrf_v1_v2_v3"])]
        for method, group in subset.groupby("method"):
            ax.plot(group[param], group.auroc, marker="o", label=method)
        ax.set(xlabel=param, ylabel="AUROC", ylim=(0, 1)); ax.legend(fontsize=8)
        save(fig, f"sensitivity_{param}")

    route_path = root / "routing_results.csv"
    if route_path.exists():
        routes = pd.read_csv(route_path)
        fig, ax = plt.subplots(figsize=(8, 4))
        if not routes.empty:
            data = routes.groupby("strategy", as_index=False).precision.mean().sort_values("precision")
            ax.bar(data.strategy, data.precision, color="#2563eb"); ax.tick_params(axis="x", rotation=25)
        ax.set(ylabel="selected label-error precision", ylim=(0, 1))
        save(fig, "routing_precision")
        bucket_cols = [c for c in routes if c.startswith("noise_rate_")]
        fig, ax = plt.subplots(figsize=(8, 4))
        if bucket_cols:
            routes[bucket_cols].mean().rename(lambda x: x.removeprefix("noise_rate_")).plot.bar(ax=ax, color="#0f766e")
        ax.set(ylabel="label-error fraction", ylim=(0, 1)); save(fig, "routing_buckets")

    real = default_methods[default_methods.get("benchmark_kind", pd.Series(index=default_methods.index, dtype=str)) == "real_noise"]
    if not real.empty and "label_type" in real:
        fig, ax = plt.subplots(figsize=(8, 4))
        data = real.groupby(["label_type", "method"], as_index=False).auroc.agg(["mean", "std", "count"]).reset_index()
        for method, group in data.groupby("method"):
            half = np.where(group["count"] > 1, student_t.ppf(.975, np.maximum(group["count"] - 1, 1)) * group["std"].fillna(0) / np.sqrt(group["count"]), 0)
            ax.errorbar(group.label_type, group["mean"], yerr=half, marker="o", label=method, color=STYLE.get(method))
        ax.set(ylabel="AUROC", ylim=(0, 1)); ax.tick_params(axis="x", rotation=20); ax.legend(fontsize=7, ncol=3)
        save(fig, "real_noise_auroc")

    budget_path = root / "budget_curves.csv"
    if budget_path.exists():
        curves = pd.read_csv(budget_path)
        fig, ax = plt.subplots(figsize=(7, 4))
        if {"budget", "clean_test_accuracy"}.issubset(curves.columns):
            by = [c for c in ("ordering", "mode") if c in curves]
            for label, grp in curves.groupby(by or ["mode"], dropna=False):
                grp = grp.groupby("budget", as_index=False).clean_test_accuracy.mean().sort_values("budget")
                ax.plot(grp.budget, grp.clean_test_accuracy, marker="o", label=str(label))
        llm_path = root / "llm_mock" / "llm_budget_curves.csv"
        if llm_path.exists():
            llm_curves = pd.read_csv(llm_path)
            if {"budget", "clean_test_accuracy", "mode"}.issubset(llm_curves.columns):
                for mode, grp in llm_curves.groupby("mode"):
                    grp = grp.groupby("budget", as_index=False).clean_test_accuracy.mean().sort_values("budget")
                    ax.plot(grp.budget, grp.clean_test_accuracy, marker="x", linestyle="--", label=f"LLM · {mode}")
        ax.set(xlabel="review budget", ylabel="clean test accuracy", ylim=(0, 1)); ax.legend(fontsize=7)
        save(fig, "budget_curves")

    eta_true = methods["eta_true"] if "eta_true" in methods else None
    if eta_true is not None and "eta_hat" in methods:
        fig, ax = plt.subplots(figsize=(5, 5))
        for noise, group in methods.groupby("noise_type"):
            ax.scatter(group.eta_true, group.eta_hat, label=noise, alpha=.7)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set(xlabel="true noise rate", ylabel="estimated noise rate", xlim=(0, 1), ylim=(0, 1)); ax.legend()
        save(fig, "eta_calibration")

    spearman_path = root / "spearman.csv"
    if spearman_path.exists():
        corr = pd.read_csv(spearman_path)
        if {"view_i", "view_j", "rho", "group"}.issubset(corr.columns):
            import seaborn as sns
            datasets = corr["dataset"].dropna().unique() if "dataset" in corr else ["all"]
            for dataset in datasets:
                current = corr[corr.dataset == dataset] if "dataset" in corr else corr
                for population in ("clean", "noisy"):
                    group = current[current.group == population]
                    if group.empty: continue
                    pivot = group.pivot_table(index="view_i", columns="view_j", values="rho", aggfunc="mean")
                    fig, ax = plt.subplots(figsize=(6, 5))
                    sns.heatmap(pivot, vmin=-1, vmax=1, center=0, annot=True, ax=ax, cmap="vlag")
                    ax.set_title(f"{dataset} · {population} views")
                    save(fig, f"view_independence_{dataset}_{population}")
    return written


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate DataDoctor benchmark figures.")
    parser.add_argument("--results", default="reports/grid_results.csv")
    parser.add_argument("--budget-curves", help="Optional CSV from benchmarks/run_budget_curve.py")
    parser.add_argument("--output-dir", default="reports/figures")
    parser.add_argument("--input-dir", help="WP2 result directory; renders the complete research figure set")
    args = parser.parse_args(argv)
    if args.input_dir:
        for path in make_all_figures(args.input_dir, args.output_dir): print(path)
        return 0
    for path in make_figures(args.results, args.output_dir):
        print(path)
    if args.budget_curves:
        print(make_budget_curve_figure(args.budget_curves, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
