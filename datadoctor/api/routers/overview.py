"""Overview: KPI summary, distributions and the given -> suggested confusion matrix (all accept the global filters)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi import APIRouter, Request

from datadoctor import service
from datadoctor.api.core import FLAGGED_BUCKETS, Filters, RunContext, json_safe
from datadoctor.api.models import Confusions, Distributions, Histogram, LabelCount, Summary
from datadoctor.api.routers import get_ctx, shows_truth

router = APIRouter(prefix="/api/{ds}", tags=["overview"])

SUSPECTED_DEFINITION = (
    "Suspected errors are the top η̂·N scored training rows by fused suspicion score, "
    "where η̂ is the estimated noise rate. It is an estimate, not a verdict."
)
BUCKET_ORDER = ("auto_flag", "llm_judge", "human_queue", "auto_clear", "too_rare_to_score")


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _hygiene_counts(ctx: RunContext) -> Dict[str, int]:
    if ctx.hygiene is None or ctx.hygiene.empty:
        return {}
    return {str(k): int(v) for k, v in ctx.hygiene["issue"].value_counts().items()}


def _review_counts(ctx: RunContext) -> Dict[str, int]:
    if not ctx.is_audit:
        return {}
    s = ctx.scores
    flagged = s["route_bucket"].isin(FLAGGED_BUCKETS)
    reviewed = s["decision_status"] != "unreviewed"
    return {
        "decisions": len(ctx.decisions),
        "reviewed_samples": int(reviewed.sum()),
        "labels_changed": int((s["decision_status"] == "changed").sum()),
        "flagged": int(flagged.sum()),
        "flagged_reviewed": int((flagged & reviewed & (s["decision_status"] != "skipped")).sum()),
        "auto_flag_remaining": int(((s["route_bucket"] == "auto_flag") & ~reviewed).sum()),
    }


def _llm_info(ctx: RunContext) -> Dict[str, Any]:
    judge = ctx.run.get("llm_judge") or {}
    usage = judge.get("usage") or {}
    provider = ctx.run.get("llm_provider_effective") or ctx.run.get("llm_provider")
    judged = int((ctx.scores["llm_source"] != "none").sum()) if ctx.is_audit else 0
    return json_safe({
        "provider": provider, "model_id": judge.get("model_id"), "mock": provider == "mock", "judged": judged,
        "calls": usage.get("calls", 0), "cache_hits": usage.get("cache_hits", 0),
        "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0),
        "virtual_cost_usd": usage.get("virtual_cost_usd", 0.0), "disabled_reason": judge.get("disabled_reason"),
    })


def _confusion_pairs(ctx: RunContext, s: pd.DataFrame, suspected: np.ndarray) -> pd.Series:
    sub = s.loc[suspected & s["suggested_label"].notna().to_numpy()]
    sub = sub.loc[sub["suggested_label"].astype("Int64") != sub["given_label"]]
    if sub.empty:
        return pd.Series(dtype=int)
    return sub.groupby(["given_label_name", "suggested_label_name"]).size().sort_values(ascending=False, kind="mergesort")


def _insights(ctx: RunContext, s: pd.DataFrame, suspected: np.ndarray, labels: List[LabelCount]) -> List[str]:
    """Plain-language findings built only from pipeline outputs (brief B3.9)."""
    out: List[str] = []
    eta = ctx.run.get("estimated_noise_rate")
    n_scored = int(s["scored"].sum())
    if eta is not None and n_scored:
        out.append(f"The estimated label-noise rate is {_pct(float(eta))}: about {int(round(float(eta) * n_scored)):,} "
                   f"of {n_scored:,} scored rows may be mislabelled (estimate).")
    ranked = [lc for lc in labels if lc.count >= 5]
    if ranked:
        worst = max(ranked, key=lambda lc: lc.suspected_rate)
        if worst.suspected:
            out.append(f"'{worst.label}' has the highest share of suspected errors: {_pct(worst.suspected_rate)} of its rows.")
    pairs = _confusion_pairs(ctx, s, suspected)
    if len(pairs):
        (g, sug), n = pairs.index[0], int(pairs.iloc[0])
        out.append(f"The most common suspected mix-up: {n:,} rows labelled '{g}' look like '{sug}'.")
    hyg = _hygiene_counts(ctx)
    parts = [f"{hyg[k]:,} {name}" for k, name in (("exact_dup", "exact-duplicate pairs"), ("near_dup", "near-duplicate pairs"),
                                                 ("cross_split_leak", "train/test leaks")) if hyg.get(k)]
    if parts:
        out.append("Data hygiene found " + ", ".join(parts) + ".")
    llm = _llm_info(ctx)
    if llm["judged"]:
        share = llm["judged"] / n_scored if n_scored else 0.0
        note = " These rationales come from the mock LLM (placeholder)." if llm["mock"] else ""
        out.append(f"The LLM judge checked {llm['judged']:,} rows ({_pct(share)} of scored rows) instead of all {n_scored:,}.{note}")
    return out


@router.get("/summary", response_model=Summary)
def summary(ds: str, request: Request) -> Summary:
    ctx = get_ctx(request, ds)
    run = ctx.run
    demo = run.get("demo") or {}
    filters = Filters.from_request(request)
    base: Dict[str, Any] = {
        "ds": ds, "kind": str(run.get("kind") or "audit"), "mode": str(run.get("mode") or "real-use"),
        "dataset_name": str(run.get("dataset_name") or ds), "file_name": (run.get("input") or {}).get("file_name"),
        "fingerprint": run.get("dataset_fingerprint"), "created_at": run.get("created_at"), "dev_data": bool(demo.get("dev_data")), "prebuilt": service.run_is_prebuilt(run),
        "input_mode": (run.get("representation") or {}).get("mode", "text"), "representation": run.get("representation"),
        "banner": demo.get("banner"), "n_rows": int(run.get("n_rows", 0)), "class_names": ctx.class_names,
        "hygiene": _hygiene_counts(ctx), "warnings": list(run.get("warnings") or []), "rare_classes": dict(run.get("rare_classes") or {}),
        "oof_folds": run.get("oof_folds"), "suspected_definition": SUSPECTED_DEFINITION,
        "settings": json_safe({
            "backbones": run.get("backbones"), "profile": run.get("profile"),
            "router_mode": (run.get("settings") or {}).get("router_mode"),
            "budget_cap_fraction": (run.get("settings") or {}).get("budget_cap_fraction"),
            "llm_provider": run.get("llm_provider_effective"), "coords_method": run.get("coords_method"),
        }),
    }
    if not ctx.is_audit:
        return Summary(**base, n_train=int(run.get("n_rows", 0)), n_test=0, n_classes=0, n_scored=0, n_filtered=int(run.get("n_rows", 0)),
                       bucket_counts={}, llm={"provider": "none", "mock": False, "judged": 0}, review={}, insights=[],
                       estimated_errors=None)
    s = ctx.scores
    mask = filters.mask(s) if filters.active() else np.ones(len(s), dtype=bool)
    suspected = ctx.suspected_mask()
    fs = s.loc[mask]
    train = fs[fs["split"] == "train"]
    labels = _label_counts(fs, suspected[mask])
    eta = run.get("estimated_noise_rate")
    n_scored = int(run.get("n_scored", int(s["scored"].sum())))
    out = Summary(
        **base,
        n_train=int(run.get("n_train", 0)), n_test=int(run.get("n_test", 0)), n_classes=len(ctx.class_names), n_scored=n_scored,
        n_filtered=int(mask.sum()), estimated_noise_rate=None if eta is None else float(eta),
        estimated_errors=None if eta is None else int(round(float(eta) * n_scored)),
        bucket_counts={str(k): int(v) for k, v in train["route_bucket"].value_counts().items()},
        llm=_llm_info(ctx), review=_review_counts(ctx), insights=_insights(ctx, s, suspected, _label_counts(s, suspected)),
    )
    if shows_truth(request, ctx):
        tr = s[s["split"] == "train"]
        out.true_noise_rate = float(tr["is_noisy"].astype(bool).mean()) if len(tr) else None
        out.injected_noise = demo.get("noise")
        out.oracle_metrics = _oracle_metrics(tr)
    return out


def _oracle_metrics(train: pd.DataFrame) -> Dict[str, Any]:
    """Detection quality of the fused score against the true labels (Benchmark view only, brief B3.13)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    sc = train[train["scored"].astype(bool)]
    y = sc["is_noisy"].astype(bool).to_numpy()
    score = sc["fused_score"].to_numpy(dtype=np.float64)
    out: Dict[str, Any] = {"n_scored": int(len(sc)), "n_noisy": int(y.sum())}
    if len(sc) == 0 or y.all() or not y.any():
        return {**out, "auroc": None, "auprc": None}
    out["auroc"] = float(roc_auc_score(y, score))
    out["auprc"] = float(average_precision_score(y, score))
    order = np.argsort(-score, kind="mergesort")
    for label, k in (("1pct", max(1, int(round(0.01 * len(sc))))), ("5pct", max(1, int(round(0.05 * len(sc))))),
                     ("num_errors", int(y.sum()))):
        hits = int(y[order[:k]].sum())
        out[f"precision_at_{label}"] = hits / k
        out[f"recall_at_{label}"] = hits / int(y.sum())
        out[f"k_at_{label}"] = k
    return out


def _label_counts(fs: pd.DataFrame, suspected: np.ndarray) -> List[LabelCount]:
    out = []
    names = fs["given_label_name"].to_numpy()
    for label in pd.unique(names):
        m = names == label
        n = int(m.sum())
        k = int(suspected[m].sum())
        out.append(LabelCount(label=str(label), count=n, suspected=k, suspected_rate=k / n if n else 0.0))
    return sorted(out, key=lambda lc: -lc.count)


def _hist(values: np.ndarray, edges: np.ndarray, caption: str) -> Histogram:
    counts, _ = np.histogram(values[np.isfinite(values)], bins=edges)
    return Histogram(edges=[float(e) for e in edges], counts=[int(c) for c in counts], caption=caption)


@router.get("/distributions", response_model=Distributions)
def distributions(ds: str, request: Request) -> Distributions:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    filters = Filters.from_request(request)
    mask = filters.mask(s) if filters.active() else np.ones(len(s), dtype=bool)
    fs = s.loc[mask]
    suspected = ctx.suspected_mask()[mask]
    u = fs.loc[fs["scored"], "u_rrf"].to_numpy(dtype=np.float64)
    lengths = fs["text"].str.split().str.len().to_numpy(dtype=np.float64)
    top = float(np.percentile(lengths, 99)) if len(lengths) else 1.0
    length_edges = np.linspace(0, max(top, 1.0), 31)
    thresholds = {k: v for k, v in (ctx.run.get("router_thresholds") or {}).items() if k in ("tau_high", "tau_low", "min_u_rrf", "eta_hat")}
    comp = fs[fs["split"] == "train"]["route_bucket"].value_counts()
    order = [b for b in BUCKET_ORDER if b in comp.index] + [b for b in comp.index if b not in BUCKET_ORDER]
    total = int(comp.sum()) or 1
    return Distributions(
        labels=_label_counts(fs, suspected),
        score_histogram=_hist(u, np.linspace(0.0, 1.0, 41), "Suspicion percentile (fused rank) of scored rows; 1.0 = most likely mislabelled."),
        thresholds=json_safe(thresholds),
        text_length_histogram=_hist(lengths, length_edges, "Words per text (99th percentile cut-off)."),
        bucket_composition=[{"bucket": b, "count": int(comp[b]), "share": int(comp[b]) / total} for b in order],
        suspected_definition=SUSPECTED_DEFINITION,
    )


@router.get("/confusions", response_model=Confusions)
def confusions(ds: str, request: Request) -> Confusions:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    filters = Filters.from_request(request)
    mask = filters.mask(s) if filters.active() else np.ones(len(s), dtype=bool)
    suspected = ctx.suspected_mask() & mask
    names = ctx.class_names
    index = {n: i for i, n in enumerate(names)}
    matrix = [[0] * len(names) for _ in names]
    sub = s.loc[suspected & s["suggested_label"].notna().to_numpy()]
    for g, sug in zip(sub["given_label_name"], sub["suggested_label_name"]):
        if g in index and sug in index:
            matrix[index[g]][index[sug]] += 1
    return Confusions(labels=names, matrix=matrix, n=int(len(sub)),
                      definition="Rows: given label. Columns: DataDoctor's suggested label. Counts cover suspected errors only. " + SUSPECTED_DEFINITION)
