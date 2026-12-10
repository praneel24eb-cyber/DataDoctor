"""Health, app config, demos, recent sessions and LLM provider status."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Query, Request

from datadoctor import __version__, service
from datadoctor.api.core import MODE_HEADER, paginate
from datadoctor.api.models import RoutingEvidence, AppConfig, DemoInfo, DemoList, Health, Page, ProviderList, ProviderStatus, SessionInfo

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", version=__version__)


def _demo_infos(request: Request) -> list:
    reg = request.app.state.registry
    default = reg.default_demo()
    out = []
    for name, path in reg.demo_sources().items():
        run = json.loads((path / "run.json").read_text(encoding="utf-8"))
        demo = run.get("demo") or {}
        out.append(DemoInfo(
            name=name, ds=name, title=str(demo.get("title") or name), is_default=name == default,
            dev_data=bool(demo.get("dev_data")), banner=demo.get("banner"), n_rows=int(run.get("n_rows", 0)),
            created_at=run.get("created_at"),
        ))
    return out


@router.get("/config", response_model=AppConfig)
def config(request: Request) -> AppConfig:
    reg = request.app.state.registry
    reports: Path = request.app.state.reports_dir
    return AppConfig(version=__version__, default_ds=reg.default_ds(), mode_header=MODE_HEADER, demos=_demo_infos(request),
                     reports_available=bool(reports and reports.is_dir()))


@router.get("/demo", response_model=DemoList)
def demos(request: Request) -> DemoList:
    infos = _demo_infos(request)
    return DemoList(demos=infos, default=next((d.name for d in infos if d.is_default), None))


@router.post("/demo/{name}/reset", response_model=DemoInfo)
def reset_demo(name: str, request: Request) -> DemoInfo:
    request.app.state.registry.reset_demo(name)
    request.app.state.contexts.invalidate(name)
    return next(d for d in _demo_infos(request) if d.name == name)


@router.get("/sessions", response_model=Page[SessionInfo])
def sessions(request: Request, page: int = 1, page_size: int = Query(50, le=500)) -> Page[SessionInfo]:
    import pandas as pd

    rows = []
    for ds, path in request.app.state.registry.sessions():
        run = json.loads((path / "run.json").read_text(encoding="utf-8"))
        rows.append({
            "ds": ds, "dataset_name": str(run.get("dataset_name") or ds), "file_name": (run.get("input") or {}).get("file_name"),
            "kind": str(run.get("kind") or "audit"), "mode": str(run.get("mode") or "real-use"), "created_at": run.get("created_at"),
            "n_rows": int(run.get("n_rows", 0)), "n_classes": len(run.get("class_names") or []),
            "llm_provider": run.get("llm_provider_effective"), "dev_data": bool((run.get("demo") or {}).get("dev_data")),
        })
    df = pd.DataFrame(rows, columns=list(SessionInfo.model_fields))
    page_df, total = paginate(df, page=page, page_size=page_size, sort=None, order="desc", allowed_sort=["created_at"],
                              default_sort="created_at")
    return Page[SessionInfo](items=[SessionInfo(**r) for r in page_df.to_dict(orient="records")], total=total, page=page,
                             page_size=page_size)


@router.get("/llm/providers", response_model=ProviderList)
def providers() -> ProviderList:
    return ProviderList(items=[ProviderStatus(**s) for s in service.llm_provider_status()])


def _routing_evidence(reports_dir: Path) -> dict:
    """Equal-size routing strategies (Disagreement vs Top-B RRF), read from the paper results report at request time."""
    import re

    none = {"available": False, "source": None, "disagreement": None, "top_b": None}
    if not reports_dir or not Path(reports_dir).is_dir():
        return none
    path = next(iter(sorted(Path(reports_dir).rglob("paper_results.md"))), None)
    if path is None:
        return none
    text = path.read_text(encoding="utf-8", errors="replace")
    start = text.find("### Equal-size routing strategies")
    if start < 0:
        return none
    end = text.find("\n### ", start + 5)
    section = text[start:] if end < 0 else text[start:end]
    rows = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3:
            nums = [re.match(r"-?\d+(?:\.\d+)?", c) for c in cells[1:3]]
            if all(nums):
                rows[cells[0].lower()] = {"precision": float(nums[0].group()), "recall": float(nums[1].group())}
    dis, top = rows.get("disagreement"), next((v for k, v in rows.items() if k.startswith("top-b")), None)
    if dis is None or top is None:
        return none
    return {"available": True, "source": f"{path.name}, section 6 (Routing)", "disagreement": dis, "top_b": top}


@router.get("/llm/routing-evidence", response_model=RoutingEvidence)
def routing_evidence(request: Request) -> RoutingEvidence:
    return RoutingEvidence(**_routing_evidence(request.app.state.reports_dir))
