"""One router per page group; all handlers read run-directory files through the cached RunContext."""

from __future__ import annotations

from fastapi import Request

from datadoctor.api.core import BENCHMARK, REAL_USE, RunContext, requested_mode


def get_ctx(request: Request, ds: str) -> RunContext:
    return request.app.state.contexts.get(ds)


def view_mode(request: Request, ctx: RunContext) -> str:
    """Real-Use if the run is Real-Use or the client asked for the Real-Use view (it can never ask for more)."""
    if ctx.mode == REAL_USE or requested_mode(request) == REAL_USE:
        return REAL_USE
    return BENCHMARK


def shows_truth(request: Request, ctx: RunContext) -> bool:
    return ctx.has_truth and view_mode(request, ctx) == BENCHMARK
