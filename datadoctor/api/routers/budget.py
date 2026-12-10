"""Review budget slider: what reviewing the top f% would find, and the precomputed fix-and-retrain curve."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from fastapi import APIRouter, Query, Request

from datadoctor.api.core import REAL_USE
from datadoctor.api.models import Budget, BudgetPoint
from datadoctor.api.routers import get_ctx, shows_truth, view_mode

router = APIRouter(prefix="/api/{ds}", tags=["budget"])

ESTIMATE_NOTE = ("Estimated, not measured: the sum over the reviewed rows of (1 - the out-of-fold probability of the given label). "
                 "Your file has no ground truth, so no one can count the real errors until a person reviews them.")


@router.get("/budget", response_model=Budget)
def budget(ds: str, request: Request, fraction: float = Query(0.02, ge=0.0, le=0.2)) -> Budget:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    scored = s[s["scored"].astype(bool)].sort_values("fused_score", ascending=False, kind="mergesort")
    n = int(len(scored))
    k = int(np.floor(fraction * n))
    top = scored.head(k)
    est = float((1.0 - top["p_given_label"].astype(float)).clip(lower=0).sum()) if "p_given_label" in top and k else 0.0
    out: Dict = dict(fraction=fraction, n_scored=n, k=k, estimated_errors_found=round(est, 1), estimate_note=ESTIMATE_NOTE)
    truth = shows_truth(request, ctx)
    if truth:
        found = int(top["is_noisy"].astype(bool).sum())
        total_noisy = int(scored["is_noisy"].astype(bool).sum())
        out.update(errors_found=found, precision=found / k if k else None, recall=found / total_noisy if total_noisy else None)

    curve = ctx.budget or {}
    points: List[BudgetPoint] = []
    if not curve.get("available"):
        out.update(curve_available=False, curve_reason=curve.get("reason") or "No fix-and-retrain curve was computed for this audit.")
    elif ctx.has_truth and view_mode(request, ctx) == REAL_USE:
        out.update(curve_available=False,
                   curve_reason="This run's retrain curve was scored against the true labels, so it is shown in Benchmark mode only.")
    else:
        accept = {round(p["fraction"], 6): p for p in curve["curves"].get("accept_suggestions", [])}
        oracle = {round(p["fraction"], 6): p for p in curve["curves"].get("oracle_fix", [])} if truth else {}
        for f in sorted(accept):
            points.append(BudgetPoint(fraction=f, k=int(accept[f]["k"]), accuracy_accept_suggestions=accept[f]["accuracy"],
                                      accuracy_oracle_fix=oracle[f]["accuracy"] if f in oracle else None))
        xs = [p.fraction for p in points]
        ys = [p.accuracy_accept_suggestions for p in points]
        out.update(curve_available=True, evaluation=curve.get("evaluation"),
                   wording=(curve.get("wording") or "").replace(", scored against the true labels", "") if not truth else curve.get("wording"),
                   baseline_accuracy=ys[0] if ys else None,
                   accuracy_at_fraction=float(np.interp(fraction, xs, ys)) if xs else None)
    return Budget(points=points, **out)
