"""FastAPI application: local server for the DataDoctor web UI (P6a).

``create_app`` wires the dataset registry, the run-context cache and the job
manager, applies the Real-Use rule to every JSON response, and serves the built
single-page app from ``datadoctor/api/static/``.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from datadoctor import __version__, service
from datadoctor.api.core import REAL_USE, RESERVED, ContextCache, Registry, requested_mode, strip_ground_truth
from datadoctor.api.jobs import JobManager

log = logging.getLogger("datadoctor.api")

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DEMO_DIR = ROOT / "demo"
DEFAULT_REPORTS_DIR = ROOT / "reports" / "full"
HTTP_ERROR_CODES = {400: "bad_request", 403: "forbidden", 404: "not_found", 405: "method_not_allowed", 409: "conflict", 413: "too_large", 422: "invalid_request"}


def dataset_of(path: str) -> Optional[str]:
    """The ``{ds}`` segment of an ``/api/{ds}/...`` path, or None for the fixed /api routes."""
    parts = path.strip("/").split("/")
    if len(parts) >= 3 and parts[0] == "api" and parts[1] not in RESERVED:
        return parts[1]
    return None


class RealUseMiddleware(BaseHTTPMiddleware):
    """Remove ground truth and oracle metrics from JSON responses in Real-Use view.

    Real-Use applies when the run itself is Real-Use or when the client asks for the
    Real-Use view (header ``x-datadoctor-mode: real-use`` or ``?mode=real-use``).
    Handlers already omit these fields; this is the second, global guarantee.
    """

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            return response
        if not response.headers.get("content-type", "").startswith("application/json"):
            return response
        real_use = requested_mode(request) == REAL_USE
        if not real_use:
            ds = dataset_of(request.url.path)
            if ds is not None:
                real_use = request.app.state.registry.mode_of(ds) == REAL_USE
        if not real_use:
            return response
        body = b"".join([chunk async for chunk in response.body_iterator])
        try:
            data = json.loads(body)
        except ValueError:
            return Response(content=body, status_code=response.status_code, headers=dict(response.headers))
        headers = {k: v for k, v in response.headers.items() if k.lower() != "content-length"}
        return JSONResponse(strip_ground_truth(data), status_code=response.status_code, headers=headers)


def _placeholder_index() -> str:
    return ("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>DataDoctor</title></head>"
            "<body style=\"font-family:system-ui,sans-serif;background:#F6F8FB;color:#1F2937;padding:40px\">"
            "<h1 style=\"color:#0B2A5B\">DataDoctor</h1><p>The web interface has not been built yet. "
            "The API is running: see <a href=\"/docs\">/docs</a>.</p></body></html>")


def create_app(
    *,
    runs_dir: Optional[Path] = None,
    demo_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    llm_cache_path: Optional[Path] = None,
    extra: Optional[Dict[str, Path]] = None,
    default_ds: Optional[str] = None,
    static_dir: Optional[Path] = None,
    sse_poll_s: float = 0.5,
) -> FastAPI:
    runs_dir = Path(runs_dir) if runs_dir is not None else service.default_runs_dir()
    demo_dir = Path(demo_dir) if demo_dir is not None else DEFAULT_DEMO_DIR
    reports_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    static_dir = Path(static_dir) if static_dir is not None else STATIC_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)

    jobs = JobManager(runs_dir, cache_dir=cache_dir, llm_cache_path=llm_cache_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        jobs.shutdown()

    app = FastAPI(title="DataDoctor", version=__version__, lifespan=lifespan,
                  description="Local API behind the DataDoctor web UI. All data stays on this machine.")
    registry = Registry(runs_dir, demo_dir, extra=extra, default_ds=default_ds)
    app.state.registry = registry
    app.state.contexts = ContextCache(registry)
    app.state.jobs = jobs
    app.state.runs_dir = runs_dir
    app.state.reports_dir = reports_dir
    app.state.cache_dir = cache_dir
    app.state.llm_cache_path = llm_cache_path
    app.state.uploads_dir = runs_dir / "_uploads"
    app.state.inspections = {}
    app.state.sse_poll_s = sse_poll_s

    app.add_middleware(RealUseMiddleware)

    # Every error body is {"detail": <friendly message>, "code": <stable machine-readable code>}; tracebacks stay in the log.
    @app.exception_handler(service.AuditError)
    async def _audit_error(request: Request, exc: service.AuditError):
        return JSONResponse({"detail": str(exc), "code": "audit_error"}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        problems = []
        for e in exc.errors():
            where = ".".join(str(p) for p in e.get("loc", ()) if p not in ("body", "query", "path"))
            problems.append(f"{where}: {e.get('msg')}" if where else str(e.get("msg")))
        return JSONResponse({"detail": "; ".join(problems) or "Invalid request.", "code": "invalid_request"}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        code = getattr(exc, "code", None) or HTTP_ERROR_CODES.get(exc.status_code, "client_error" if exc.status_code < 500 else "server_error")
        return JSONResponse({"detail": exc.detail if isinstance(exc.detail, str) else str(exc.detail), "code": code},
                            status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        log.exception("Unhandled error on %s", request.url.path)
        return JSONResponse({"detail": "Something went wrong on the DataDoctor server. The details are in the server log.",
                             "code": "server_error"}, status_code=500)

    from datadoctor.api.routers import analysis, benchmark, budget, export, hygiene, intake, overview, review, system

    # Fixed /api/... routes first, then the /api/{ds}/... ones.
    for module in (system, benchmark, intake, overview, hygiene, analysis, review, export, budget):
        app.include_router(module.router)

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
    def api_not_found(rest: str):
        raise HTTPException(404, f"No API endpoint /api/{rest}.")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        root = static_dir.resolve()
        if full_path:
            candidate = (root / full_path).resolve()
            if root in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
        index = root / "index.html"
        if index.is_file():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
        return Response(_placeholder_index(), media_type="text/html")

    return app
