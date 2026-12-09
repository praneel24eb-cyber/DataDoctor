"""Aggregate per-cell benchmark results into seed-aware summaries."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def exact_sign_flip_p(values: np.ndarray) -> float:
    """Two-sided exact sign-flip p-value for paired independent-unit differences."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan")
    observed = abs(float(x.mean()))
    signs = np.asarray(list(product((-1.0, 1.0), repeat=len(x))))
    permuted = np.abs((signs * x).mean(axis=1))
    return float(np.mean(permuted >= observed - 1e-14))


def _holm(pvalues: pd.Series) -> pd.Series:
    p = pvalues.to_numpy(float)
    valid = np.isfinite(p)
    out = np.full(len(p), np.nan)
    idx = np.flatnonzero(valid)
    order = idx[np.argsort(p[idx])]
    running = 0.0
    m = len(order)
    for rank, pos in enumerate(order):
        running = max(running, (m - rank) * p[pos])
        out[pos] = min(1.0, running)
    return pd.Series(out, index=pvalues.index)


def _ci(values: np.ndarray) -> tuple[float, float, float, int]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(np.mean(x)) if n else float("nan")
    if n < 2:
        return mean, float("nan"), float("nan"), n
    half = float(t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half, n


def _markdown_table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = ["" if pd.isna(v) else str(v).replace("|", "\\|") for v in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def aggregate(input_dir: str | Path, *, seed_bootstrap: int = 0) -> dict[str, pd.DataFrame]:
    root = Path(input_dir)
    output = root / "stats"
    output.mkdir(parents=True, exist_ok=True)
    methods = pd.read_csv(root / "method_results.csv")
    if "f1_at_estimated_noise_rate" not in methods and "f1_at_noise_rate" in methods:
        methods["f1_at_estimated_noise_rate"] = methods["f1_at_noise_rate"]
    keys = [c for c in ("dataset", "benchmark_kind", "noise_type", "noise_rate", "label_type", "method", "k", "kappa") if c in methods]
    metrics = [c for c in ("auroc", "auprc", "precision_at_5pct", "recall_at_5pct", "f1_at_estimated_noise_rate", "f1_at_true_noise_rate", "eta_hat", "eta_true", "eta_abs_error") if c in methods]
    rows = []
    for key, group in methods.groupby(keys, dropna=False):
        vals = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for metric in metrics:
            mean, low, high, n = _ci(group[metric].to_numpy())
            rows.append({**vals, "metric": metric, "mean": mean, "std": float(group[metric].std(ddof=1)) if n > 1 else np.nan, "n_seeds": n, "ci_low": low, "ci_high": high})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "summary.csv", index=False)

    metric_names = [m for m in ("auroc", "auprc", "precision_at_5pct", "recall_at_5pct", "f1_at_estimated_noise_rate") if m in methods]
    default = methods[(methods["method"] == "rrf_v1_v2_v3") & (methods["k"] == 15) & (methods["kappa"] == 60)]
    comparisons = []
    condition_comparisons = []
    condition_keys = [c for c in ("dataset", "benchmark_kind", "noise_type", "noise_rate", "label_type") if c in methods]
    for dataset, data in default.groupby("dataset"):
        for metric in metric_names:
            ref = data.set_index(condition_keys + ["seed"])[metric]
            for method in sorted(set(methods["method"]) - {"rrf_v1_v2_v3"}):
                cand = methods[(methods.dataset == dataset) & (methods.method == method) & (methods.k == 15) & (methods.kappa == 60)]
                if cand.empty: continue
                paired = cand.set_index(condition_keys + ["seed"])[metric].to_frame("candidate").join(ref.rename("reference"), how="inner")
                if paired.empty: continue
                by_seed = paired.assign(diff=lambda d: d.reference - d.candidate).groupby("seed")["diff"].mean()
                mean, _, _, n = _ci(by_seed.to_numpy())
                if n > 1:
                    rng = np.random.default_rng(42)
                    draws = int(seed_bootstrap) if seed_bootstrap > 0 else 10000
                    samples = rng.choice(by_seed.to_numpy(float), size=(draws, n), replace=True).mean(axis=1)
                    low, high = np.quantile(samples, [.025, .975]).tolist()
                else: low = high = np.nan
                comparisons.append({"dataset": dataset, "metric": metric, "method": method, "mean_difference": mean, "ci_low": low, "ci_high": high, "ci_method": "seed bootstrap, approximate" if n > 1 else "unavailable", "n_independent_units": n, "n_conditions": int(paired.reset_index()[condition_keys].drop_duplicates().shape[0]), "wins": int((by_seed > 0).sum()), "losses": int((by_seed < 0).sum()), "p_exact_sign_flip": exact_sign_flip_p(by_seed.to_numpy())})
                by_condition = paired.assign(diff=lambda d: d.reference - d.candidate).groupby(condition_keys)["diff"]
                for condition, diffs in by_condition:
                    condition = condition if isinstance(condition, tuple) else (condition,)
                    cm, clo, chi, cn = _ci(diffs.to_numpy())
                    condition_comparisons.append({"dataset": dataset, "metric": metric, "method": method,
                        **dict(zip(condition_keys, condition)), "mean_difference": cm, "std": float(diffs.std(ddof=1)) if cn > 1 else np.nan,
                        "ci_low": clo, "ci_high": chi, "n_seeds": cn})
    paired_df = pd.DataFrame(comparisons)
    if not paired_df.empty:
        paired_df["p_holm"] = paired_df.groupby(["dataset", "metric"])["p_exact_sign_flip"].transform(_holm)
    paired_df.to_csv(output / "paired_vs_datadoctor.csv", index=False)
    pd.DataFrame(condition_comparisons).to_csv(output / "paired_by_condition.csv", index=False)

    routing_path = root / "routing_results.csv"
    routing_summary = pd.DataFrame()
    if routing_path.exists():
        routing = pd.read_csv(routing_path)
        if "seed" in routing:
            routing[routing.seed == 42].to_csv(output / "router_validation_seed42.csv", index=False)
            routing = routing[routing.seed != 42].copy()
        rkeys = [c for c in ("dataset", "benchmark_kind", "noise_type", "noise_rate", "label_type", "router_mode", "spread_delta", "strategy") if c in routing]
        rr = []
        for key, group in routing.groupby(rkeys, dropna=False):
            vals = dict(zip(rkeys, key if isinstance(key, tuple) else (key,)))
            for metric in ("precision", "recall", "coverage", "n_routed"):
                if metric not in group: continue
                mean, low, high, n = _ci(group[metric].to_numpy())
                rr.append({**vals, "metric": metric, "mean": mean, "ci_low": low, "ci_high": high, "n_seeds": n})
        routing_summary = pd.DataFrame(rr)
        routing_summary.to_csv(output / "routing_summary.csv", index=False)
        route_paired = []
        for metric in ("precision", "recall"):
            if metric not in routing: continue
            base_keys = [c for c in ("dataset", "benchmark_kind", "noise_type", "noise_rate", "label_type", "router_mode", "spread_delta", "seed") if c in routing]
            wide = routing.pivot_table(index=base_keys, columns="strategy", values=metric, aggfunc="mean").reset_index()
            for comparator in ("top_b_rrf", "random_b"):
                if not {"disagreement", comparator}.issubset(wide.columns): continue
                wide["difference"] = wide["disagreement"] - wide[comparator]
                for dataset, dgroup in wide.groupby("dataset"):
                    by_seed = dgroup.groupby("seed")["difference"].mean()
                    route_paired.append({"dataset": dataset, "metric": metric, "comparison": f"disagreement_vs_{comparator}",
                        "mean_difference": float(by_seed.mean()), "n_independent_units": len(by_seed),
                        "p_exact_sign_flip": exact_sign_flip_p(by_seed.to_numpy())})
        pd.DataFrame(route_paired).to_csv(output / "routing_paired.csv", index=False)

    budget_path = root / "budget_curves.csv"
    if budget_path.exists():
        budget = pd.read_csv(budget_path)
        bkeys = [c for c in ("dataset", "benchmark_kind", "noise_type", "noise_rate", "label_type", "ordering", "mode", "budget") if c in budget]
        bmetric = "clean_test_accuracy" if "clean_test_accuracy" in budget else "R(b)"
        b_rows = []
        for key, group in budget.groupby(bkeys, dropna=False):
            vals = dict(zip(bkeys, key if isinstance(key, tuple) else (key,)))
            mean, low, high, n = _ci(group[bmetric].to_numpy())
            b_rows.append({**vals, "metric": bmetric, "mean": mean, "ci_low": low, "ci_high": high, "n_seeds": n})
        pd.DataFrame(b_rows).to_csv(output / "budget_summary.csv", index=False)

    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    if not summary.empty:
        (tables / "main_results.md").write_text(_markdown_table(summary), encoding="utf-8")
        summary.to_latex(tables / "main_results.tex", index=False, float_format="%.3f")
        for param in ("k", "kappa"):
            ablation = summary[(summary.metric == "auroc") & summary.method.isin(["v2", "v2_B", "deep_knn", "simifeat_r", "rrf_v1_v2_v3"])]
            fixed_param, fixed_value = ("kappa", 60) if param == "k" else ("k", 15)
            if fixed_param in ablation:
                ablation = ablation[ablation[fixed_param] == fixed_value]
            if not ablation.empty:
                ablation.to_csv(output / f"ablation_{param}.csv", index=False)
                (tables / f"ablation_{param}.md").write_text(_markdown_table(ablation), encoding="utf-8")
                ablation.to_latex(tables / f"ablation_{param}.tex", index=False, float_format="%.3f")
    if not paired_df.empty:
        (tables / "pooled_significance.md").write_text(_markdown_table(paired_df), encoding="utf-8")
        paired_df.to_latex(tables / "pooled_significance.tex", index=False, float_format="%.3f")
    llm_files = list(root.glob("**/llm_relabel_comparison.csv"))
    if llm_files:
        llm = pd.concat([pd.read_csv(p) for p in llm_files], ignore_index=True)
        llm_metrics = [m for m in ("acc_llm", "acc_ensemble_excl", "acc_ensemble_incl", "harm_llm", "harm_ensemble_excl", "coverage", "mcnemar_p_vs_excl") if m in llm]
        llm_keys = [c for c in ("dataset", "noise_type", "router_mode", "strategy") if c in llm]
        rows = []
        for key, group in llm.groupby(llm_keys, dropna=False):
            vals = dict(zip(llm_keys, key if isinstance(key, tuple) else (key,)))
            for metric in llm_metrics:
                mean, low, high, n = _ci(group[metric].to_numpy())
                rows.append({**vals, "metric": metric, "mean": mean, "ci_low": low, "ci_high": high, "n_seeds": n})
        llm_summary = pd.DataFrame(rows)
        llm_summary.to_csv(output / "llm_summary.csv", index=False)
        (tables / "llm_results.md").write_text(_markdown_table(llm_summary), encoding="utf-8")
        llm_summary.to_latex(tables / "llm_results.tex", index=False, float_format="%.3f")
    return {"summary": summary, "paired": paired_df, "routing": routing_summary}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="reports/full")
    parser.add_argument("--seed-bootstrap", type=int, default=0)
    args = parser.parse_args()
    frames = aggregate(args.input_dir, seed_bootstrap=args.seed_bootstrap)
    print(f"Wrote aggregate statistics to {Path(args.input_dir) / 'stats'}")
    for name, frame in frames.items(): print(f"{name}: {len(frame)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
