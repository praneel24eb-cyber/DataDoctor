"""Export and report: preview of the corrected dataset, the export itself, the audit log and file downloads."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from datadoctor import service
from datadoctor.api.core import REAL_USE, RunContext
from datadoctor.api.models import ExportIn, ExportOut, ExportPreview, FileInfo, ReportOut
from datadoctor.api.routers import get_ctx, view_mode
from datadoctor.review.outputs import ExportError, corrected_frame, hygiene_drops

router = APIRouter(prefix="/api/{ds}", tags=["export"])

SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
# Files that may hold ground truth for a Benchmark run; the Real-Use view gets the report_real_use.* versions.
TRUTH_FILES = {"report.html", "report.md"}
RUN_FILES = {"hygiene.csv", "run.json", "budget_curve.json"}


def _file_url(ds: str, name: str) -> str:
    return f"/api/{ds}/files/{name}"


def _files(ctx: RunContext, real_use: bool) -> List[FileInfo]:
    out = []
    exports = ctx.path / "exports"
    if exports.is_dir():
        for p in sorted(exports.iterdir()):
            if p.is_file() and SAFE_NAME.match(p.name) and not (real_use and ctx.has_truth and p.name in TRUTH_FILES):
                out.append(FileInfo(name=p.name, url=_file_url(ctx.ds, p.name), size=p.stat().st_size))
    for name in sorted(RUN_FILES):
        p = ctx.path / name
        if p.is_file() and not (real_use and ctx.has_truth and name == "budget_curve.json"):
            out.append(FileInfo(name=name, url=_file_url(ctx.ds, name), size=p.stat().st_size))
    return out


@router.post("/export/preview", response_model=ExportPreview)
def export_preview(ds: str, body: ExportIn, request: Request) -> ExportPreview:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    try:
        corrected = corrected_frame(s, ctx.class_names, ctx.decisions, body.policy)
    except ExportError as exc:
        raise HTTPException(422, str(exc))
    drops = hygiene_drops(ctx.hygiene, drop_exact_duplicates=body.drop_exact_duplicates, drop_test_leakage=body.drop_test_leakage)
    kept = corrected[~corrected["sample_id"].isin(list(drops))]
    changed = kept[kept["changed"]]
    dist = []
    for name in ctx.class_names:
        before = int((corrected["original_label"] == name).sum())
        after = int((kept["final_label"] == name).sum())
        dist.append({"label": name, "before": before, "after": after, "delta": after - before})
    mock = bool(((kept["label_source"] == "llm_accepted") & (kept.get("llm_source", "") == "mock")).any())
    return ExportPreview(
        policy=body.policy, rows_in_run=int(len(corrected)), rows_exported=int(len(kept)), rows_dropped=int(len(drops)),
        rows_changed=int(len(changed)), changed_by_source={str(k): int(v) for k, v in changed["label_source"].value_counts().items()},
        label_distribution=dist, mock_llm_suggestions_applied=mock,
    )


@router.post("/export", response_model=ExportOut)
def export(ds: str, body: ExportIn, request: Request) -> ExportOut:
    ctx = get_ctx(request, ds)
    ctx.require_audit()
    try:
        service.export_run(ctx.path, body.policy, drop_exact_duplicates=body.drop_exact_duplicates, drop_test_leakage=body.drop_test_leakage)
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    real_use = view_mode(request, ctx) == REAL_USE
    if real_use and ctx.has_truth:
        service.build_report(ctx.path, hide_ground_truth=True)
    log = json.loads((ctx.path / "exports" / "audit_log.json").read_text(encoding="utf-8"))
    request.app.state.contexts.invalidate(ds)
    return ExportOut(summary=log.get("summary", {}), warnings=log.get("warnings", []), files=_files(ctx, real_use))


@router.get("/export", response_class=FileResponse,
            responses={200: {"description": "The corrected dataset as a file download."}})
def export_download(ds: str, request: Request, format: Literal["csv", "input", "parquet"] = "csv",
                    policy: Literal["reviewed_only", "reviewed_plus_llm_accepted", "reviewed_plus_auto_flag"] = "reviewed_only",
                    drop_exact_duplicates: bool = False, drop_test_leakage: bool = False) -> FileResponse:
    """Export under ``policy`` and download it: ``csv`` (corrected.csv), ``input`` (the input's own format) or ``parquet``."""
    ctx = get_ctx(request, ds)
    ctx.require_audit()
    try:
        files = service.export_run(ctx.path, policy, drop_exact_duplicates=drop_exact_duplicates, drop_test_leakage=drop_test_leakage)
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    request.app.state.contexts.invalidate(ds)
    path = Path(files["corrected_csv"])
    if format == "input":
        path = Path(files.get("corrected_input_format") or path)
    elif format == "parquet":
        import pandas as pd

        target = path.with_suffix(".parquet")
        pd.read_csv(path, keep_default_na=False, na_values=[""]).to_parquet(target, index=False)
        path = target
    return FileResponse(path, filename=path.name, content_disposition_type="attachment")


@router.get("/export/audit-log")
def audit_log(ds: str, request: Request) -> dict:
    ctx = get_ctx(request, ds)
    p = ctx.path / "exports" / "audit_log.json"
    if not p.exists():
        raise HTTPException(404, "No export yet: run an export first to create the audit log.")
    return json.loads(p.read_text(encoding="utf-8"))


@router.post("/report", response_model=ReportOut)
def report(ds: str, request: Request) -> ReportOut:
    ctx = get_ctx(request, ds)
    hide = view_mode(request, ctx) == REAL_USE and ctx.has_truth
    files = service.build_report(ctx.path, hide_ground_truth=hide)
    html = Path(files["report_html"]).name
    md = Path(files["report_md"]).name
    return ReportOut(html_url=_file_url(ds, html), md_url=_file_url(ds, md), real_use_view=hide or ctx.mode == REAL_USE)


@router.get("/files", response_model=List[FileInfo])
def files(ds: str, request: Request) -> List[FileInfo]:
    ctx = get_ctx(request, ds)
    return _files(ctx, view_mode(request, ctx) == REAL_USE)


@router.get("/files/{name}")
def file(ds: str, name: str, request: Request) -> FileResponse:
    ctx = get_ctx(request, ds)
    if not SAFE_NAME.match(name) or name.startswith("."):
        raise HTTPException(404, "No such file.")
    allowed = {f.name for f in _files(ctx, view_mode(request, ctx) == REAL_USE)}
    if name not in allowed:
        if name in TRUTH_FILES and ctx.has_truth:
            raise HTTPException(403, "This report shows ground truth. In Real-Use view, download report_real_use.html instead.")
        raise HTTPException(404, f"No file called {name!r} for this audit.")
    path = ctx.path / name if name in RUN_FILES else ctx.path / "exports" / name
    disposition = "inline" if name.endswith((".html", ".json", ".md")) else "attachment"
    return FileResponse(path, filename=name, content_disposition_type=disposition)
