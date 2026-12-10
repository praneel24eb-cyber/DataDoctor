"""Data Intake: upload, column mapping + validation, audit jobs (SSE progress), live-LLM plan and run."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from datadoctor import service
from datadoctor.api.core import CodedHTTPException, json_safe, paginate
from datadoctor.api.jobs import TERMINAL
from datadoctor.api.models import (
    AuditIn, ColumnInfo, JobOut, LivePlanOut, LiveRunIn, LLMPreRun, MappingIn, Page, Preview, QualityScanOut, SettingsIn, UploadOut,
    ValidateIn, ValidateOut,
)
from datadoctor.api.routers import get_ctx

router = APIRouter(prefix="/api", tags=["intake"])

MAX_UPLOAD_BYTES = 1024 * 1024 * 1024  # 1 GiB
PREVIEW_ROWS = 100
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


def _uploads(request: Request) -> Path:
    path: Path = request.app.state.uploads_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def _upload_path(request: Request, dataset_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{16}", dataset_id or ""):
        raise HTTPException(404, "Unknown upload. Upload the file again on Data Intake.")
    folder = _uploads(request) / dataset_id
    files = [p for p in folder.iterdir() if p.is_file() and p.name != "meta.json"] if folder.is_dir() else []
    if not files:
        raise HTTPException(404, "Unknown upload. Upload the file again on Data Intake.")
    return files[0]


def _inspect(request: Request, dataset_id: str, header: Optional[bool]) -> service.FileInspection:
    cache: Dict[Tuple[str, Optional[bool]], service.FileInspection] = request.app.state.inspections
    key = (dataset_id, header)
    if key not in cache:
        try:
            cache[key] = service.inspect_file(_upload_path(request, dataset_id), header=header)
        except service.AuditError as exc:
            raise HTTPException(422, str(exc))
        if len(cache) > 32:
            cache.pop(next(iter(cache)))
    return cache[key]


def _upload_out(dataset_id: str, insp: service.FileInspection) -> UploadOut:
    df = insp.dataframe
    cols = []
    for c in df.columns:
        s = df[c]
        non_null = s.dropna()
        cols.append(ColumnInfo(name=str(c), dtype=str(s.dtype), n_unique=int(non_null.astype(str).nunique()),
                               n_missing=int(s.isna().sum()), example=None if non_null.empty else str(non_null.iloc[0])[:200]))
    preview = df.head(PREVIEW_ROWS)
    return UploadOut(
        dataset_id=dataset_id, file_name=insp.path.name, format=insp.format, encoding=insp.encoding, n_rows=int(len(df)),
        columns=cols, suggestion=json_safe(insp.suggestion.to_dict()),
        preview=Preview(columns=[str(c) for c in preview.columns], rows=[json_safe(r) for r in preview.to_dict(orient="records")]),
        warnings=list(insp.warnings), details=json_safe(insp.details),
    )


@router.post("/datasets/upload", response_model=UploadOut)
async def upload(request: Request, file: UploadFile = File(...), header: Optional[str] = Form(None)) -> UploadOut:
    """Upload any DD4 file (CSV, TSV, JSON/JSONL, xlsx, Parquet, fastText/tab .txt, or a zip of <label>/*.txt)."""
    name = _SAFE_NAME.sub("_", Path(file.filename or "upload").name).strip() or "upload"
    staging = _uploads(request) / f".incoming-{hashlib.sha1(name.encode()).hexdigest()[:8]}-{id(file)}"
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / name
    digest = hashlib.sha256()
    size = 0
    with open(target, "wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                shutil.rmtree(staging, ignore_errors=True)
                raise HTTPException(413, "The file is larger than 1 GB. Use the CLI (datadoctor audit) for very large files.")
            digest.update(chunk)
            out.write(chunk)
    if size == 0:
        shutil.rmtree(staging, ignore_errors=True)
        raise HTTPException(422, "The file is empty.")
    dataset_id = digest.hexdigest()[:16]
    final = _uploads(request) / dataset_id
    if final.exists():
        shutil.rmtree(staging, ignore_errors=True)
    else:
        staging.replace(final)
    hdr = None if header in (None, "", "auto") else header.lower() in ("1", "true", "yes")
    return _upload_out(dataset_id, _inspect(request, dataset_id, hdr))


@router.get("/datasets/{dataset_id}", response_model=UploadOut)
def get_upload(dataset_id: str, request: Request, header: Optional[bool] = None) -> UploadOut:
    return _upload_out(dataset_id, _inspect(request, dataset_id, header))


def _mapping(insp: service.FileInspection, m: MappingIn) -> service.ColumnMapping:
    sug = insp.suggestion
    text_join = m.text_join or None
    mode = m.mode or ("tabular" if sug.mode == "tabular" else "text")
    return service.ColumnMapping(
        text_col=m.text_col or (text_join[0] if text_join else sug.text_col) or "",
        mode=mode,
        feature_cols=m.feature_cols,
        merge_label_variants=m.merge_label_variants,
        label_col=m.label_col if m.label_col is not None else sug.label_col,
        split_col=m.split_col,
        id_col=m.id_col,
        true_label_col=m.true_label_col,
        text_join=text_join,
    )


def _settings(s: SettingsIn) -> service.AuditSettings:
    max_rows = service.QUICK_AUDIT_ROWS if s.quick else s.max_rows
    try:
        settings = service.settings_for_profile(
            s.profile, mode=s.mode, llm_provider=s.llm_provider, degraded_reference_policy=s.degraded_reference_policy,
            budget_cap_fraction=s.budget_cap_fraction, max_rows=max_rows, llm_selection=s.llm_selection,
        )
        settings.validate()
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    return settings


def _llm_pre_run(settings: service.AuditSettings, n_rows: int, n_classes: int = 0, avg_text_chars: float = 200.0) -> LLMPreRun:
    status = service.llm_provider_status(settings.llm_provider)
    live = settings.llm_provider in service.LIVE_LLM_PROVIDERS
    extra: Dict[str, Any] = {}
    max_calls = int(math.ceil(settings.budget_cap_fraction * n_rows)) if settings.llm_provider != "none" else 0
    rpm = float(status["max_rpm"]) if status.get("max_rpm") else None
    minutes = round(max_calls / rpm, 1) if live and rpm else None
    cost = None
    if live:
        from datadoctor.router.llm_config import compute_virtual_cost_usd, load_llm_config

        pcfg = load_llm_config().get("providers", {}).get(settings.llm_provider, {})
        cost = round(float(compute_virtual_cost_usd(max_calls * service.EST_INPUT_TOKENS_PER_CALL,
                                                    max_calls * service.EST_OUTPUT_TOKENS_PER_CALL, pcfg)), 6)
    if settings.llm_provider == "none":
        message = "No LLM: routed samples stay in the review queue."
    elif not live:
        message = "Mock LLM: offline placeholder rationales, always labelled 'Mock LLM (placeholder)'."
    elif not status["available"]:
        message = status["reason"]
    elif settings.llm_provider == "groq":
        from datadoctor.router.live_guard import live_plan_numbers

        nums = live_plan_numbers("groq", max_calls, n_classes or 3, avg_text_chars)
        extra = {"est_total_tokens": nums["est_total_tokens"], "tokens_per_day": nums["tokens_per_day"],
                 "requests_per_day": nums["requests_per_day"], "fits_in_one_day": nums["fits_in_one_day"],
                 "days_needed": nums["days_needed"], "day_warning": nums["warning"]}
        minutes = nums["est_minutes"]
        message = (f"Groq (live). Free on Groq's free plan; rate-limited. Sends the text of up to {max_calls} row(s) "
                   f"({settings.budget_cap_fraction * 100:g}% of {n_rows}) to Groq, fewer if answers are already saved. "
                   f"Estimate: about {minutes:g} min and {nums['est_total_tokens']:,} tokens, against {nums['tokens_per_day']:,} tokens per day. "
                   "The run never makes more calls than this.")
        if nums["warning"]:
            message += " " + nums["warning"]
    else:
        message = (f"{settings.llm_provider.capitalize()} (live). Sends the text of up to {max_calls} row(s) "
                   f"({settings.budget_cap_fraction * 100:g}% of {n_rows}) to {settings.llm_provider}, fewer if cached. "
                   f"Rate limit {rpm:g} per minute: at most about {minutes} min. The run never makes more calls than this.")
    return LLMPreRun(provider=settings.llm_provider, live=live, available=bool(status["available"]), reason=status["reason"],
                     max_calls=max_calls, max_rpm=rpm, estimated_minutes_at_most=minutes, estimated_virtual_cost_usd_at_most=cost,
                     message=message, **extra)


@router.post("/datasets/{dataset_id}/validate", response_model=ValidateOut)
def validate(dataset_id: str, body: ValidateIn, request: Request) -> ValidateOut:
    insp = _inspect(request, dataset_id, body.header)
    mapping = _mapping(insp, body.mapping)
    settings = _settings(body.settings)
    try:
        report = service.validate_input(insp, mapping, settings)
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    vd = json_safe(report.to_dict())
    plan = llm = run_id = None
    existing = False
    if report.can_audit_labels:
        plan = json_safe(service.plan_audit(insp, mapping, settings, cache_dir=request.app.state.cache_dir,
                                            runs_dir=request.app.state.runs_dir).to_dict())
        text_name = mapping.effective_text_col
        avg_chars = float(insp.dataframe[text_name].astype(str).str.len().mean()) if text_name in insp.dataframe.columns else 200.0
        llm = _llm_pre_run(settings, int(min(report.rows_kept, settings.max_rows or report.rows_kept)), int(report.n_classes), avg_chars)
        run_id = service.compute_run_id(insp.sha256, mapping, settings)
        existing = service.run_is_complete(request.app.state.runs_dir / run_id)
    balance = [{"label": k, "count": int(v)} for k, v in sorted(report.class_counts.items(), key=lambda kv: -kv[1])]
    return ValidateOut(dataset_id=dataset_id, mapping=json_safe(mapping.__dict__), validation=vd, can_audit=bool(report.can_audit_labels),
                       blocking_reason=report.blocking_reason, hygiene_only_available=bool(report.hygiene_only_available),
                       plan=plan, llm=llm, run_id=run_id, existing_run=existing, class_balance=balance)


def _quality_dir(request: Request, dataset_id: str) -> Path:
    _upload_path(request, dataset_id)  # 404 for an unknown upload
    return _uploads(request) / dataset_id / "quality"


def _quality_out(dataset_id: str, out_dir: Path) -> QualityScanOut:
    data = json.loads((out_dir / "quality.json").read_text(encoding="utf-8"))
    base = f"/api/datasets/{dataset_id}/quality-scan"
    return QualityScanOut(dataset_id=dataset_id, annotated_url=f"{base}/annotated.csv", report_url=f"{base}/report.html",
                          **{k: data[k] for k in ("file_name", "n_rows", "n_columns", "profile", "findings", "n_findings", "summary", "notes", "disclaimer")})


@router.post("/datasets/{dataset_id}/quality-scan", response_model=QualityScanOut)
def quality_scan(dataset_id: str, request: Request, header: Optional[bool] = None) -> QualityScanOut:
    """Profile the columns and flag duplicates, outliers and sign/range anomalies. Works without a label column.
    This is a data-quality scan, not label-error detection; the uploaded file is never changed."""
    from datadoctor import quality

    insp = _inspect(request, dataset_id, header)
    out_dir = _quality_dir(request, dataset_id)
    try:
        quality.scan_file(insp.path, out_dir, inspection=insp)
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    return _quality_out(dataset_id, out_dir)


@router.get("/datasets/{dataset_id}/quality-scan", response_model=QualityScanOut)
def get_quality_scan(dataset_id: str, request: Request) -> QualityScanOut:
    out_dir = _quality_dir(request, dataset_id)
    if not (out_dir / "quality.json").exists():
        raise HTTPException(404, "No data-quality scan has been run for this file yet.")
    return _quality_out(dataset_id, out_dir)


@router.get("/datasets/{dataset_id}/quality-scan/{name}")
def quality_scan_file(dataset_id: str, name: str, request: Request):
    from fastapi.responses import FileResponse

    files = {"annotated.csv": "text/csv", "report.html": "text/html"}
    out_dir = _quality_dir(request, dataset_id)
    if name not in files or not (out_dir / name).exists():
        raise HTTPException(404, "Unknown file. Run the data-quality scan first.")
    return FileResponse(out_dir / name, media_type=files[name],
                        filename=name if name.endswith(".csv") else None)


@router.post("/audits", response_model=JobOut)
def start_audit(body: AuditIn, request: Request) -> JobOut:
    jobs = request.app.state.jobs
    insp = _inspect(request, body.dataset_id, body.header)
    path = _upload_path(request, body.dataset_id)
    mapping = _mapping(insp, body.mapping)
    runs_dir, cache_dir, llm_cache = request.app.state.runs_dir, request.app.state.cache_dir, request.app.state.llm_cache_path
    if body.hygiene_only:
        if not service._has_text(insp, mapping):
            raise HTTPException(422, "A duplicate scan needs a text column. Choose the text column first.")
        hyg_settings = service.AuditSettings(backbone_a=service.PROFILES[body.settings.profile][0], llm_provider="none")
        hyg_mapping = service.ColumnMapping(text_col=mapping.text_col, label_col=None, split_col=mapping.split_col, text_join=mapping.text_join)
        job_id = service.compute_run_id(insp.sha256, hyg_mapping, hyg_settings) + "h"

        def work(progress):
            return service.run_hygiene_only(path, mapping.text_col, split_col=mapping.split_col, text_join=mapping.text_join,
                                            backbone_a=hyg_settings.backbone_a, runs_dir=runs_dir, cache_dir=cache_dir,
                                            progress_cb=progress, inspection=insp)

        state = jobs.submit(job_id, "hygiene_only", f"Hygiene scan of {insp.path.name}", work, {"file_name": insp.path.name})
        return JobOut(**state)
    settings = _settings(body.settings)
    if settings.llm_provider in service.LIVE_LLM_PROVIDERS:
        status = service.llm_provider_status(settings.llm_provider)
        if not status["available"]:
            raise HTTPException(422, status["reason"])
        if not body.confirm_live:
            raise HTTPException(422, "Live LLM calls need the confirmation checkbox. Nothing was started.")
    report = service.validate_input(insp, mapping, settings)
    if not report.can_audit_labels:
        raise HTTPException(422, report.blocking_reason or "This file cannot be audited.")
    job_id = service.compute_run_id(insp.sha256, mapping, settings)
    max_calls = _llm_pre_run(settings, int(min(report.rows_kept, settings.max_rows or report.rows_kept))).max_calls

    def work(progress):
        return service.run_audit(path, mapping, settings, runs_dir=runs_dir, cache_dir=cache_dir, llm_cache_path=llm_cache,
                                 confirm_live=body.confirm_live, max_llm_calls=max_calls if settings.llm_provider in service.LIVE_LLM_PROVIDERS else None,
                                 progress_cb=progress, inspection=insp)

    info = {"file_name": insp.path.name, "llm_provider": settings.llm_provider, "max_rows": settings.max_rows}
    return JobOut(**jobs.submit(job_id, "audit", f"Audit of {insp.path.name}", work, info))


@router.get("/audits", response_model=Page[JobOut])
def list_jobs(request: Request, page: int = 1, page_size: int = Query(50, le=500)) -> Page[JobOut]:
    rows = request.app.state.jobs.list()
    df = pd.DataFrame({"i": range(len(rows))})
    page_df, total = paginate(df, page=page, page_size=page_size, sort=None, order="asc", allowed_sort=["i"])
    return Page[JobOut](items=[JobOut(**rows[i]) for i in page_df["i"]], total=total, page=page, page_size=page_size)


def _job(request: Request, job_id: str) -> Dict[str, Any]:
    state = request.app.state.jobs.get(job_id)
    if state is None:
        raise HTTPException(404, "No audit job with that id. It may have been removed; start the audit again.")
    return state


@router.get("/audits/{job_id}", response_model=JobOut)
def get_job(job_id: str, request: Request) -> JobOut:
    return JobOut(**_job(request, job_id))


@router.post("/audits/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: str, request: Request) -> JobOut:
    _job(request, job_id)
    return JobOut(**request.app.state.jobs.cancel(job_id))


@router.get("/audits/{job_id}/events", response_class=StreamingResponse,
            responses={200: {"content": {"text/event-stream": {}}, "description": "Server-sent events: one 'progress' event per change, then 'done'."}})
async def job_events(job_id: str, request: Request) -> StreamingResponse:
    _job(request, job_id)
    jobs = request.app.state.jobs
    poll = float(getattr(request.app.state, "sse_poll_s", 0.5))

    async def stream():
        last = None
        while True:
            if await request.is_disconnected():
                return
            state = jobs.get(job_id)
            if state is None:
                return
            if state.get("version") != last:
                last = state.get("version")
                yield f"event: progress\ndata: {json.dumps(state, default=str)}\n\n"
            if state.get("status") in TERMINAL:
                yield f"event: done\ndata: {json.dumps(state, default=str)}\n\n"
                return
            await asyncio.sleep(poll)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# --- live LLM on an existing audit (P5) ----------------------------------------------------------


@router.get("/{ds}/llm/plan", response_model=LivePlanOut)
def live_plan(ds: str, request: Request, provider: str = "groq") -> LivePlanOut:
    ctx = get_ctx(request, ds)
    try:
        plan = service.plan_live_llm(ctx.path, provider, llm_cache_path=request.app.state.llm_cache_path)
    except service.LiveLLMUnavailableForPrebuiltRun as exc:
        raise CodedHTTPException(409, str(exc), exc.code)
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    return LivePlanOut(**plan.to_dict())


@router.post("/{ds}/llm/live", response_model=JobOut)
def live_run(ds: str, body: LiveRunIn, request: Request) -> JobOut:
    ctx = get_ctx(request, ds)
    if service.run_is_prebuilt(ctx.run):  # before anything else: no plan, no key lookup, no LLM call
        raise CodedHTTPException(409, service.PREBUILT_LIVE_MESSAGE, service.LiveLLMUnavailableForPrebuiltRun.code)
    try:
        plan = service.plan_live_llm(ctx.path, body.provider, llm_cache_path=request.app.state.llm_cache_path)
    except service.LiveLLMUnavailableForPrebuiltRun as exc:
        raise CodedHTTPException(409, str(exc), exc.code)
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    if not plan.available:
        raise HTTPException(422, plan.reason)
    if not body.confirm_live:
        raise HTTPException(422, f"{plan.message} Nothing was sent: tick the confirmation to make these calls.")
    settings = service.AuditSettings(**{**ctx.run["settings"], "llm_provider": body.provider})
    mapping = service.ColumnMapping(**ctx.run["column_mapping"])  # present: prebuilt runs were refused above
    job_id = service.compute_run_id(str(ctx.run["input"]["sha256"]), mapping, settings)
    state = request.app.state
    max_calls = plan.planned_calls if body.max_calls is None else min(body.max_calls, plan.planned_calls)

    def work(progress):
        return service.run_live_llm(ctx.path, body.provider, confirm_live=True, max_calls=max_calls, runs_dir=state.runs_dir,
                                    cache_dir=state.cache_dir, llm_cache_path=state.llm_cache_path, progress_cb=progress)

    return JobOut(**state.jobs.submit(job_id, "live_llm", f"Live {body.provider} judge on {ctx.run.get('dataset_name')}", work,
                                      {"source_ds": ds, "planned_calls": plan.planned_calls}))
