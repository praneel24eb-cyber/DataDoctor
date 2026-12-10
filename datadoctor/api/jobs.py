"""Background audit jobs (brief C5, DD8).

A job runs ``service.run_audit`` (or the hygiene-only scan, or a confirmed live-LLM
re-run) in a worker thread. Its state lives in ``runs/<run_id>/job.json`` (the job
id is the run id), so a page refresh or a second browser tab re-attaches to it.
Jobs left "running" by a server that stopped are marked "interrupted" at start-up;
starting the same audit again resumes from the embedding cache and checkpoints.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from datadoctor import service

TERMINAL = ("complete", "failed", "cancelled", "interrupted")
JOB_FILE = "job.json"
WRITE_EVERY_S = 0.5


class JobCancelled(Exception):
    """Raised from the progress callback when the user cancels a job."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    job_id: str
    kind: str  # audit | hygiene_only | live_llm
    title: str
    status: str = "queued"
    stage: Optional[str] = None
    fraction: float = 0.0
    message: str = "Waiting to start"
    stages: List[str] = field(default_factory=lambda: list(service.STAGES))
    completed_stages: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=_now)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    run_id: Optional[str] = None
    reused: bool = False
    cache_stats: Dict[str, Any] = field(default_factory=dict)
    info: Dict[str, Any] = field(default_factory=dict)
    live: Optional[Dict[str, Any]] = None  # live LLM judging status (uploads): calls, tokens, rate, ETA, answers so far
    version: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "stage": self.stage,
            "fraction": round(float(self.fraction), 4),
            "message": self.message,
            "stages": self.stages,
            "completed_stages": self.completed_stages,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "run_id": self.run_id,
            "reused": self.reused,
            "cache_stats": self.cache_stats,
            "info": self.info,
            "live": self.live,
            "version": self.version,
        }


class JobManager:
    def __init__(self, runs_dir: Path, *, cache_dir: Optional[Path] = None, llm_cache_path: Optional[Path] = None,
                 max_workers: int = 1):
        self.runs_dir = Path(runs_dir)
        self.cache_dir = cache_dir
        self.llm_cache_path = llm_cache_path
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dd-audit")
        self._mark_interrupted()

    # persistence -------------------------------------------------------------
    def _job_path(self, job_id: str) -> Path:
        return self.runs_dir / job_id / JOB_FILE

    def _write(self, job: Job) -> None:
        path = self._job_path(job.job_id)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{JOB_FILE}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(job.to_dict(), indent=2, default=str), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            # The run directory is being finalised (renamed into place); the next write lands.
            pass

    def _mark_interrupted(self) -> None:
        if not self.runs_dir.is_dir():
            return
        for path in self.runs_dir.glob(f"*/{JOB_FILE}"):
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if state.get("status") not in TERMINAL:
                state["status"] = "interrupted"
                state["message"] = "The server stopped while this audit ran. Start it again: cached embeddings make it quicker."
                state["finished_at"] = _now()
                path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # access ------------------------------------------------------------------
    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return job.to_dict()
        path = self._job_path(job_id)
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def list(self) -> List[Dict[str, Any]]:
        seen = {}
        if self.runs_dir.is_dir():
            for path in self.runs_dir.glob(f"*/{JOB_FILE}"):
                try:
                    state = json.loads(path.read_text(encoding="utf-8"))
                    seen[state["job_id"]] = state
                except (OSError, json.JSONDecodeError, KeyError):
                    continue
        with self._lock:
            for job in self._jobs.values():
                seen[job.job_id] = job.to_dict()
        return sorted(seen.values(), key=lambda s: s.get("created_at") or "", reverse=True)

    def cancel(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return self.get(job_id)
        if job.status not in TERMINAL:
            job.cancel_event.set()
            if job.status == "queued":
                self._finish(job, "cancelled", "Cancelled before it started.")
        return job.to_dict()

    # running -----------------------------------------------------------------
    def submit(self, job_id: str, kind: str, title: str, work: Callable[[Callable[[str, float, str], None]], Any],
               info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Start ``work(progress_cb)`` unless the same job is already queued or running."""
        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is not None and existing.status not in TERMINAL:
                return existing.to_dict()
            job = Job(job_id=job_id, kind=kind, title=title, info=dict(info or {}))
            if kind == "hygiene_only":
                job.stages = ["parse", "embedding_A", "hygiene", "write", "report"]
            self._jobs[job_id] = job
        self._write(job)
        self._pool.submit(self._run, job, work)
        return job.to_dict()

    def _progress(self, job: Job) -> Callable[[str, float, str], None]:
        last_write = [0.0]

        def cb(stage: str, fraction: float, message: str) -> None:
            if job.cancel_event.is_set():
                raise JobCancelled()
            with self._lock:
                if job.stage and job.stage != stage and job.stage not in job.completed_stages:
                    job.completed_stages.append(job.stage)
                job.stage = stage
                job.fraction = max(job.fraction, min(max(float(fraction), 0.0), 1.0))
                job.message = message
                job.version += 1
            now = time.monotonic()
            if now - last_write[0] >= WRITE_EVERY_S:
                last_write[0] = now
                self._write(job)

        def live(snapshot: Dict[str, Any]) -> None:
            with self._lock:
                job.live = snapshot
                job.version += 1

        cb.live = live  # type: ignore[attr-defined]
        return cb

    def _finish(self, job: Job, status: str, message: str, error: Optional[str] = None) -> None:
        with self._lock:
            job.status = status
            job.message = message
            job.error = error
            job.finished_at = _now()
            if status == "complete":
                job.fraction = 1.0
                if job.stage and job.stage not in job.completed_stages:
                    job.completed_stages.append(job.stage)
            job.version += 1
        self._write(job)

    def _run(self, job: Job, work: Callable[[Callable[[str, float, str], None]], Any]) -> None:
        if job.cancel_event.is_set():
            self._finish(job, "cancelled", "Cancelled before it started.")
            return
        with self._lock:
            job.status = "running"
            job.started_at = _now()
            job.message = "Starting"
            job.version += 1
        self._write(job)
        try:
            result = work(self._progress(job))
        except JobCancelled:
            self._finish(job, "cancelled", "Cancelled. Nothing was saved; starting again reuses cached embeddings.")
            return
        except service.AuditError as exc:
            self._finish(job, "failed", str(exc), error=str(exc))
            return
        except Exception as exc:  # never a raw stack trace in the UI (rule 7); keep it in the job file
            detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self._finish(job, "failed", "The audit stopped because of an internal error. The details are in job.json; please report them.",
                         error=detail)
            return
        with self._lock:
            job.run_id = result.run_id
            job.reused = bool(result.reused)
            job.cache_stats = dict(result.run.get("cache_stats") or {})
            if result.run_id != job.job_id:
                job.info["result_run_id"] = result.run_id
        self._finish(job, "complete", "Identical audit already existed; reused it." if result.reused else "Audit complete.")

    def shutdown(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            job.cancel_event.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
