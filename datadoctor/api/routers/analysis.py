"""Detection views, routing and LLM judge analytics (read from scores.parquet and run.json)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from scipy.stats import spearmanr

from datadoctor.api.core import Filters, json_safe, records, stratified_sample
from datadoctor.api.models import Correlations, Histogram, LLMOutcomes, LLMUsage, ReferencePool, RoutingSummary, ScatterOut
from datadoctor.api.routers import get_ctx, shows_truth

router = APIRouter(prefix="/api/{ds}", tags=["analysis"])

VIEWS = {"v1": "u_v1", "v2": "u_v2", "v2_B": "u_v2_B", "v3": "u_v3", "rrf": "u_rrf"}
BUCKETS = ("auto_flag", "llm_judge", "human_queue", "auto_clear")


def _scored(ctx, request) -> pd.DataFrame:
    s = ctx.require_audit()
    s = Filters.from_request(request).apply(s)
    return s[s["scored"]]


@router.get("/views/correlations", response_model=Correlations)
def view_correlations(ds: str, request: Request) -> Correlations:
    ctx = get_ctx(request, ds)
    s = _scored(ctx, request)
    names = ["v1", "v2", "v2_B", "v3"]
    cols = [VIEWS[n] for n in names]
    matrix = [[None] * len(names) for _ in names]
    if len(s) >= 3:
        for i, a in enumerate(cols):
            for j, b in enumerate(cols):
                rho = spearmanr(s[a], s[b]).statistic if i != j else 1.0
                matrix[i][j] = None if rho is None or np.isnan(rho) else float(rho)
    return Correlations(views=names, matrix=matrix, n=int(len(s)))


def _scatter(ctx, request, x: str, y: str, max_points: int) -> ScatterOut:
    if x not in VIEWS or y not in VIEWS:
        raise HTTPException(422, f"x and y must be among {list(VIEWS)}.")
    s = _scored(ctx, request)
    keep = s["route_bucket"].isin(["auto_flag", "llm_judge"]).to_numpy()
    sample = stratified_sample(s, max_points, keep, by="route_bucket")
    cols = ["sample_id", VIEWS[x], VIEWS[y], "route_bucket", "given_label_name", "decision_status"]
    if shows_truth(request, ctx):
        cols.append("is_noisy")
    pts = sample[cols].rename(columns={VIEWS[x]: "x", VIEWS[y]: "y"})
    return ScatterOut(x=x, y=y, points=records(pts), total=int(len(s)), sampled=len(sample) < len(s))


@router.get("/views/scatter", response_model=ScatterOut)
def view_scatter(ds: str, request: Request, x: str = "v1", y: str = "v2", max_points: int = Query(5000, ge=100, le=20000)) -> ScatterOut:
    return _scatter(get_ctx(request, ds), request, x, y, max_points)


@router.get("/routing/scatter", response_model=ScatterOut)
def routing_scatter(ds: str, request: Request, max_points: int = Query(5000, ge=100, le=20000)) -> ScatterOut:
    """V1 vs V2 percentiles coloured by bucket: the router's decision space (brief B6.3)."""
    return _scatter(get_ctx(request, ds), request, "v1", "v2", max_points)


@router.get("/routing/summary", response_model=RoutingSummary)
def routing_summary(ds: str, request: Request) -> RoutingSummary:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    train = Filters.from_request(request).apply(s)
    train = train[train["split"] == "train"]
    run = ctx.run
    counts = {str(k): int(v) for k, v in train["route_bucket"].value_counts().items()}
    judged = train[train["llm_source"] != "none"]
    agree = int((judged["llm_suggested_label"].astype("Int64") == judged["given_label"]).fillna(False).sum())
    no_answer = int(judged["llm_suggested_label"].isna().sum())
    change = int(len(judged) - agree - no_answer)
    nodes = [{"name": "All training rows"}] + [{"name": b} for b in counts]
    links = [{"source": "All training rows", "target": b, "value": v} for b, v in counts.items() if v]
    if len(judged):
        nodes += [{"name": "LLM confirms label"}, {"name": "LLM suggests change"}, {"name": "LLM gave no answer"}]
        links += [{"source": "llm_judge", "target": t, "value": v} for t, v in
                  (("LLM confirms label", agree), ("LLM suggests change", change), ("LLM gave no answer", no_answer)) if v]
    judge = run.get("llm_judge") or {}
    n_scored = int(run.get("n_scored", 0))
    provider = run.get("llm_provider_effective")
    out = RoutingSummary(
        router_mode=(run.get("settings") or {}).get("router_mode"),
        thresholds=json_safe(run.get("router_thresholds") or {}),
        budget_cap_fraction=float((run.get("settings") or {}).get("budget_cap_fraction", 0.02)),
        bucket_counts=counts, sankey={"nodes": nodes, "links": links},
        llm_calls_used=int((judge.get("usage") or {}).get("calls", 0)), llm_rows_judged=int(len(judged)), n_scored=n_scored,
        llm_share=(len(judged) / n_scored) if n_scored else None, send_all_calls=n_scored, llm_provider=provider,
        mock_llm=provider == "mock", llm_disabled_reason=judge.get("disabled_reason"),
    )
    if shows_truth(request, ctx):
        rates: Dict[str, float | None] = {}
        for b in BUCKETS:
            sub = train[train["route_bucket"] == b]
            rates[b] = float(sub["is_noisy"].astype(bool).mean()) if len(sub) else None
        out.per_bucket_true_noise_rate = rates
    return out


@router.get("/llm/usage", response_model=LLMUsage)
def llm_usage(ds: str, request: Request) -> LLMUsage:
    ctx = get_ctx(request, ds)
    run = ctx.run
    judge = run.get("llm_judge") or {}
    provider = run.get("llm_provider_effective")
    return LLMUsage(provider=provider, model_id=judge.get("model_id"), mock=provider == "mock", usage=json_safe(judge.get("usage") or {}),
                    parse_errors=int(judge.get("parse_errors", 0) or 0), disabled_reason=judge.get("disabled_reason"),
                    reference_pool_degraded=judge.get("reference_pool_degraded"))


@router.get("/llm/reference-pool", response_model=ReferencePool)
def llm_reference_pool(ds: str, request: Request) -> ReferencePool:
    ctx = get_ctx(request, ds)
    judge = ctx.run.get("llm_judge") or {}
    routing = ctx.run.get("llm_routing") or {}
    return ReferencePool(degraded=judge.get("reference_pool_degraded"), policy=routing.get("degraded_reference_policy"),
                         effective_prompt_mode=judge.get("effective_prompt_mode") or routing.get("effective_prompt_mode"),
                         routed_to_human_queue=routing.get("routed_to_human_queue"))


@router.get("/llm/outcomes", response_model=LLMOutcomes)
def llm_outcomes(ds: str, request: Request) -> LLMOutcomes:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    judged = s[s["llm_source"] != "none"]
    agree = int((judged["llm_suggested_label"].astype("Int64") == judged["given_label"]).fillna(False).sum())
    no_answer = int(judged["llm_suggested_label"].isna().sum())
    counts, edges = np.histogram(judged["llm_confidence"].dropna().to_numpy(dtype=np.float64), bins=np.linspace(0, 1, 11))
    provider = ctx.run.get("llm_provider_effective")
    return LLMOutcomes(judged=int(len(judged)), confirmed_given=agree, suggested_change=int(len(judged) - agree - no_answer), no_answer=no_answer,
                       confidence_histogram=Histogram(edges=[float(e) for e in edges], counts=[int(c) for c in counts],
                                                      caption="Confidence the LLM reported for its answer."),
                       mock=provider == "mock")

