"""Research results (Benchmark mode only): tables and figures written by the benchmark runner.

Reads ``reports_dir`` (the grid output: grid_results.csv, method_results.csv, stats/,
figures/; LLM evaluation under ``llm/``). Never recomputes anything. When the files
are missing every endpoint answers ``available: false`` with a reason.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from datadoctor.api.core import REAL_USE, paginate, records, requested_mode
from datadoctor.api.models import BenchmarkOverview, TablePage

router = APIRouter(prefix="/api/benchmark", tags=["benchmark"])

NOT_YET = "Research results are not available yet: no benchmark output was found in {path}."
REAL_USE_ONLY = "Research results use ground truth, so they are shown in Benchmark mode only."
TABLES = {
    "results": "method_results.csv",
    "grid": "grid_results.csv",
    "routing": "routing_results.csv",
    "routing_summary": "stats/routing_summary.csv",
    "budget_curves": "budget_curves.csv",
    "budget_summary": "stats/budget_summary.csv",
    "summary": "stats/summary.csv",
    "significance": "stats/paired_vs_datadoctor.csv",
    "paired_by_condition": "stats/paired_by_condition.csv",
    "spearman": "spearman.csv",
    "ablation_k": "stats/ablation_k.csv",
    "ablation_kappa": "stats/ablation_kappa.csv",
    "llm_budget_curves": "llm/llm_budget_curves.csv",
    "llm_clean_test": "llm/llm_clean_test.csv",
    "llm_relabel": "llm/llm_relabel_comparison.csv",
    "llm_routing": "llm/llm_routing_summary.csv",
}
FILTER_COLUMNS = ("dataset", "noise_type", "noise_rate", "method", "seed", "metric", "router_mode", "ordering", "mode")


def _root(request: Request) -> Optional[Path]:
    return request.app.state.reports_dir


def _blocked(request: Request) -> Optional[str]:
    if requested_mode(request) == REAL_USE:
        return REAL_USE_ONLY
    root = _root(request)
    if root is None or not (root / "method_results.csv").exists():
        return NOT_YET.format(path=root)
    return None


def _table(request: Request, key: str, page: int, page_size: int, sort: Optional[str], order: str) -> TablePage:
    reason = _blocked(request)
    rel = TABLES[key]
    path = _root(request) / rel if reason is None else None
    if reason is None and not path.exists():
        reason = f"{rel} was not produced by this benchmark run."
    if reason:
        return TablePage(items=[], total=0, page=page, page_size=page_size, available=False, reason=reason)
    df = pd.read_csv(path)
    qp = request.query_params
    for col in FILTER_COLUMNS:
        if qp.get(col) and col in df:
            wanted = [v for v in qp[col].split(",") if v]
            df = df[df[col].astype(str).isin(wanted)]
    page_df, total = paginate(df, page=page, page_size=page_size, sort=sort, order=order, allowed_sort=list(df.columns))
    return TablePage(items=records(page_df), total=total, page=page, page_size=page_size, available=True, columns=list(df.columns),
                     source=rel)


def _endpoint(key: str):
    def handler(request: Request, page: int = 1, page_size: int = Query(100, le=500), sort: Optional[str] = None,
                order: str = "asc") -> TablePage:
        return _table(request, key, page, page_size, sort, order)

    handler.__name__ = f"benchmark_{key}"
    return handler


for _key in TABLES:
    router.add_api_route(f"/{_key.replace('_', '-')}", _endpoint(_key), methods=["GET"], response_model=TablePage,
                         name=f"benchmark_{_key}")


@router.get("/overview", response_model=BenchmarkOverview)
def overview(request: Request) -> BenchmarkOverview:
    reason = _blocked(request)
    if reason:
        return BenchmarkOverview(available=False, reason=reason)
    root = _root(request)
    m = pd.read_csv(root / "method_results.csv")
    figures = sorted(p.name for p in (root / "figures").glob("*.png")) if (root / "figures").is_dir() else []

    def _u(col: str) -> List[Any]:
        return sorted(m[col].dropna().unique().tolist()) if col in m else []

    return BenchmarkOverview(
        available=True, datasets=[str(v) for v in _u("dataset")], noise_types=[str(v) for v in _u("noise_type")],
        noise_rates=[float(v) for v in _u("noise_rate")], methods=[str(v) for v in _u("method")], seeds=[int(v) for v in _u("seed")],
        n_cells=int(m[["dataset", "noise_type", "noise_rate", "seed"]].drop_duplicates().shape[0]) if len(m) else 0,
        figures=figures, tables={k: (root / v).exists() for k, v in TABLES.items()},
    )


@router.get("/noise-estimation", response_model=TablePage)
def noise_estimation(request: Request) -> TablePage:
    """Estimated vs true noise rate per cell (one row per cell; the same η̂ is shared by every method)."""
    reason = _blocked(request)
    if reason:
        return TablePage(items=[], total=0, page=1, page_size=0, available=False, reason=reason)
    m = pd.read_csv(_root(request) / "method_results.csv")
    cols = [c for c in ("dataset", "noise_type", "noise_rate", "seed", "eta_hat", "eta_true", "eta_abs_error") if c in m]
    df = m[cols].drop_duplicates(subset=[c for c in ("dataset", "noise_type", "noise_rate", "seed") if c in cols])
    return TablePage(items=records(df), total=int(len(df)), page=1, page_size=int(len(df)), available=True, columns=cols,
                     source="method_results.csv")


@router.get("/llm-eval")
def llm_eval(request: Request) -> Dict[str, Any]:
    """The LLM-judge evaluation (benchmarks/run_llm_eval.py): usage plus its four small tables, unpaginated."""
    reason = _blocked(request)
    root = _root(request)
    if reason is None and not (root / "llm").is_dir():
        reason = "The LLM-judge evaluation has not been run for these results (no llm/ folder)."
    if reason:
        return {"available": False, "reason": reason}
    usage_path = root / "llm" / "llm_usage.json"
    out: Dict[str, Any] = {"available": True, "usage": json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else None,
                           "tables": {}}
    for key in ("llm_routing", "llm_budget_curves", "llm_clean_test", "llm_relabel"):
        p = root / TABLES[key]
        out["tables"][key] = records(pd.read_csv(p)) if p.exists() else None
    return out


@router.get("/manifests")
def manifests(request: Request) -> Dict[str, Any]:
    reason = _blocked(request)
    if reason:
        return {"available": False, "reason": reason}
    root = _root(request)
    out: Dict[str, Any] = {"available": True}
    for name, rel in (("grid", "run_manifest.json"), ("llm", "llm/run_manifest.json"), ("llm_usage", "llm/llm_usage.json")):
        p = root / rel
        out[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return out


@router.get("/figures/{name}")
def figure(name: str, request: Request) -> FileResponse:
    reason = _blocked(request)
    if reason:
        raise HTTPException(404, reason)
    root = (_root(request) / "figures").resolve()
    path = (root / name).resolve()
    if path.parent != root or path.suffix.lower() not in (".png", ".svg") or not path.is_file():
        raise HTTPException(404, "No such figure.")
    return FileResponse(path)
