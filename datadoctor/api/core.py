"""Shared API plumbing: dataset registry, cached run context, Real-Use stripping, filters and pagination.

Handlers only read and reshape run-directory files (brief C1); nothing here trains
or recomputes a model.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
from functools import cached_property
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from fastapi import HTTPException, Request

from datadoctor import service


class CodedHTTPException(HTTPException):
    """An HTTP error with a stable machine-readable ``code`` next to the friendly message."""

    def __init__(self, status_code: int, detail: str, code: str) -> None:
        super().__init__(status_code, detail)
        self.code = code

REAL_USE = "real-use"
BENCHMARK = "benchmark"
MODE_HEADER = "x-datadoctor-mode"
# First path segments under /api/ that are not dataset ids.
RESERVED = {"health", "config", "demo", "sessions", "datasets", "audits", "llm", "benchmark", "files"}
DEMO_COPY_PREFIX = "demo-"
DEFAULT_DEMO_ORDER = ("ag_news_asym20_seed42", "dev_synthetic")

# Real-Use rule (brief golden rule): never send ground truth or oracle metrics.
FORBIDDEN_KEYS = frozenset(
    {
        "true_label", "true_label_name", "true_label_id", "is_noisy", "clean_label", "noisy",
        "oracle_fix", "injected_noise", "true_noise_rate", "measured_noise_rate", "errors_found",
        "precision", "recall", "f1", "auroc", "auprc", "per_bucket_true_noise_rate", "true_error_rate",
        "has_ground_truth", "eta_true",
    }
)
FORBIDDEN_PREFIXES = ("true_", "oracle", "is_noisy", "precision_", "recall_", "noise_rate_", "auroc", "auprc", "eta_true", "f1_")
FORBIDDEN_SUBSTRINGS = ("oracle",)


def is_forbidden_key(key: Any) -> bool:
    return isinstance(key, str) and (key in FORBIDDEN_KEYS or key.startswith(FORBIDDEN_PREFIXES)
                                     or any(s in key for s in FORBIDDEN_SUBSTRINGS))


def strip_ground_truth(value: Any) -> Any:
    """Remove every ground-truth / oracle key, at any depth."""
    if isinstance(value, dict):
        return {k: strip_ground_truth(v) for k, v in value.items() if not is_forbidden_key(k)}
    if isinstance(value, list):
        return [strip_ground_truth(v) for v in value]
    return value


def requested_mode(request: Request) -> Optional[str]:
    raw = request.headers.get(MODE_HEADER) or request.query_params.get("mode")
    return REAL_USE if raw and raw.strip().lower() in (REAL_USE, "real_use", "realuse", "real") else None


def json_safe(value: Any) -> Any:
    """numpy / pandas scalars to plain JSON values; NaN and inf to None."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return [json_safe(r) for r in df.to_dict(orient="records")]


# ---------------------------------------------------------------------------
# Registry: dataset id -> run directory
# ---------------------------------------------------------------------------


class Registry:
    """Resolves ``{ds}``: a run id under ``runs_dir``, a demo name, or an extra directory.

    Demos are served from a working copy under ``runs_dir/demo-<name>`` so that
    reviewing and exporting never modify the committed demo files.
    """

    def __init__(self, runs_dir: Path, demo_dir: Optional[Path] = None, extra: Optional[Dict[str, Path]] = None,
                 default_ds: Optional[str] = None):
        self.runs_dir = Path(runs_dir)
        self.demo_dir = Path(demo_dir) if demo_dir is not None else None
        self.extra = {k: Path(v) for k, v in (extra or {}).items()}
        self._default = default_ds
        self._lock = threading.Lock()

    # demos -----------------------------------------------------------------
    def demo_sources(self) -> Dict[str, Path]:
        out: Dict[str, Path] = {}
        if self.demo_dir is not None and self.demo_dir.is_dir():
            for d in sorted(self.demo_dir.iterdir()):
                if d.is_dir() and service.run_is_complete(d):
                    out[d.name] = d
        return out

    def default_demo(self) -> Optional[str]:
        sources = self.demo_sources()
        for name in DEFAULT_DEMO_ORDER:
            if name in sources:
                return name
        return next(iter(sources), None)

    def default_ds(self) -> Optional[str]:
        return self._default or self.default_demo()

    def _demo_copy(self, name: str, source: Path) -> Path:
        target = self.runs_dir / f"{DEMO_COPY_PREFIX}{name}"
        with self._lock:
            fresh = False
            if service.run_is_complete(target):
                src_run = json.loads((source / "run.json").read_text(encoding="utf-8"))
                cur_run = json.loads((target / "run.json").read_text(encoding="utf-8"))
                fresh = src_run.get("created_at") == cur_run.get("created_at") and src_run.get("run_id") == cur_run.get("run_id")
            if not fresh:
                if target.exists():
                    shutil.rmtree(target)
                tmp = self.runs_dir / f".copy-{DEMO_COPY_PREFIX}{name}"
                if tmp.exists():
                    shutil.rmtree(tmp)
                self.runs_dir.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, tmp)
                tmp.replace(target)
        return target

    def reset_demo(self, name: str) -> Path:
        sources = self.demo_sources()
        if name not in sources:
            raise HTTPException(404, f"No demo named {name!r}.")
        target = self.runs_dir / f"{DEMO_COPY_PREFIX}{name}"
        with self._lock:
            if target.exists():
                shutil.rmtree(target)
        return self._demo_copy(name, sources[name])

    # resolution ------------------------------------------------------------
    def resolve(self, ds: str) -> Path:
        if not ds or "/" in ds or "\\" in ds or ds.startswith("."):
            raise HTTPException(404, "Unknown dataset.")
        if ds in self.extra and service.run_is_complete(self.extra[ds]):
            return self.extra[ds]
        sources = self.demo_sources()
        if ds in sources:
            return self._demo_copy(ds, sources[ds])
        path = self.runs_dir / ds
        if service.run_is_complete(path):
            return path
        raise HTTPException(404, f"No completed audit called {ds!r}. Open Home to pick a demo or a recent session.")

    def run_json(self, ds: str) -> Dict[str, Any]:
        return json.loads((self.resolve(ds) / "run.json").read_text(encoding="utf-8"))

    def mode_of(self, ds: str) -> Optional[str]:
        try:
            return str(self.run_json(ds).get("mode") or REAL_USE)
        except HTTPException:
            return None

    def sessions(self) -> List[Tuple[str, Path]]:
        out: List[Tuple[str, Path]] = [(k, v) for k, v in self.extra.items() if service.run_is_complete(v)]
        if self.runs_dir.is_dir():
            for d in self.runs_dir.iterdir():
                if d.is_dir() and not d.name.startswith((".", "_", DEMO_COPY_PREFIX)) and service.run_is_complete(d):
                    out.append((d.name, d))
        return out


# ---------------------------------------------------------------------------
# Run context (cached per run directory state)
# ---------------------------------------------------------------------------

DECISION_STATUS = {
    "confirm_original": "confirmed",
    "dismiss": "dismissed",
    "skip": "skipped",
}
STATUSES = ("unreviewed", "confirmed", "changed", "dismissed", "skipped")
FLAGGED_BUCKETS = ("auto_flag", "llm_judge", "human_queue")


@dataclass
class RunContext:
    ds: str
    path: Path
    run: Dict[str, Any]
    scores: Optional[pd.DataFrame]
    neighbours: Optional[pd.DataFrame]
    coords: Optional[pd.DataFrame]
    hygiene: pd.DataFrame
    budget: Dict[str, Any]
    decisions: List[Dict[str, Any]] = field(default_factory=list)

    @cached_property
    def source_ids(self) -> Dict[int, str]:
        """The user's own row id (the mapped id column of the input file) by sample_id; empty when there is none."""
        s = self.scores
        if s is None or "source_id" not in s.columns:
            return {}
        return {int(a): str(b) for a, b in zip(s["sample_id"], s["source_id"]) if b is not None and str(b) not in ("", "nan", "None")}

    @property
    def mode(self) -> str:
        return str(self.run.get("mode") or REAL_USE)

    @property
    def is_audit(self) -> bool:
        return self.scores is not None

    @property
    def has_truth(self) -> bool:
        return self.is_audit and self.mode == BENCHMARK and "true_label" in self.scores.columns

    @property
    def class_names(self) -> List[str]:
        return list(self.run.get("class_names") or [])

    def require_audit(self) -> pd.DataFrame:
        if self.scores is None:
            raise HTTPException(409, "This is a hygiene-only scan (no labels), so this view is not available. Open Data Hygiene instead.")
        return self.scores

    def suspected_mask(self) -> np.ndarray:
        """The top η̂·N scored rows by fused score: what the estimate says is wrong."""
        s = self.require_audit()
        scored = s["scored"].to_numpy(dtype=bool)
        n_est = int(round(float(self.run.get("estimated_noise_rate") or 0.0) * int(scored.sum())))
        mask = np.zeros(len(s), dtype=bool)
        if n_est > 0:
            order = s.loc[scored, "fused_score"].sort_values(ascending=False, kind="mergesort").index[:n_est]
            mask[s.index.get_indexer(order)] = True
        return mask


class ContextCache:
    def __init__(self, registry: Registry):
        self.registry = registry
        self._cache: Dict[str, Tuple[Tuple, RunContext]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _stamp(path: Path) -> Tuple:
        def mt(p: Path) -> int:
            return p.stat().st_mtime_ns if p.exists() else 0

        return (str(path), mt(path / "run.json"), mt(path / "review.sqlite"), mt(path / "scores.parquet"))

    def get(self, ds: str) -> RunContext:
        path = self.registry.resolve(ds)
        stamp = self._stamp(path)
        with self._lock:
            hit = self._cache.get(ds)
            if hit and hit[0] == stamp:
                return hit[1]
        data = service.load_run(path)
        budget_path = path / "budget_curve.json"
        budget = json.loads(budget_path.read_text(encoding="utf-8")) if budget_path.exists() else {"available": False}
        decisions = service.list_decisions(path) if data.scores is not None else []
        scores = _merge_decisions(data.scores, decisions) if data.scores is not None else None
        ctx = RunContext(ds=ds, path=path, run=data.run, scores=scores, neighbours=data.neighbours, coords=data.coords,
                         hygiene=data.hygiene, budget=budget, decisions=decisions)
        with self._lock:
            self._cache[ds] = (stamp, ctx)
        return ctx

    def invalidate(self, ds: str) -> None:
        with self._lock:
            self._cache.pop(ds, None)


def _merge_decisions(scores: pd.DataFrame, decisions: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    s = scores.copy()
    latest: Dict[int, Dict[str, Any]] = {}
    for d in sorted(decisions, key=lambda d: int(d["decision_id"])):
        latest[int(d["sample_id"])] = d
    status, final, did, reviewer, decision = [], [], [], [], []
    for sid, given in zip(s["sample_id"].to_numpy(), s["given_label"].to_numpy()):
        d = latest.get(int(sid))
        if d is None:
            status.append("unreviewed"); final.append(np.nan); did.append(np.nan); reviewer.append(None); decision.append(None)
            continue
        fl = d.get("final_label")
        if d["decision"] in DECISION_STATUS:
            st = DECISION_STATUS[d["decision"]]
        else:
            st = "changed" if fl is not None and int(fl) != int(given) else "confirmed"
        status.append(st)
        final.append(np.nan if fl is None else float(fl))
        did.append(float(d["decision_id"]))
        reviewer.append(d.get("reviewer"))
        decision.append(d["decision"])
    s["decision_status"] = status
    s["decision"] = decision
    s["final_label"] = pd.array(final, dtype="Float64").astype("Int64")
    s["decision_id"] = pd.array(did, dtype="Float64").astype("Int64")
    s["reviewer"] = reviewer
    return s


# ---------------------------------------------------------------------------
# Filters (brief A4) and pagination
# ---------------------------------------------------------------------------


def _csv_values(value: Optional[str]) -> List[str]:
    return [v.strip() for v in str(value or "").split(",") if v.strip()]


@dataclass
class Filters:
    classes: List[str] = field(default_factory=list)
    splits: List[str] = field(default_factory=list)
    buckets: List[str] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    min_u: Optional[float] = None
    max_u: Optional[float] = None
    q: Optional[str] = None

    @classmethod
    def from_request(cls, request: Request) -> "Filters":
        qp = request.query_params

        def _float(name: str) -> Optional[float]:
            raw = qp.get(name)
            if raw in (None, ""):
                return None
            try:
                return float(raw)
            except ValueError:
                raise HTTPException(422, f"{name} must be a number between 0 and 1.")

        return cls(
            classes=_csv_values(qp.get("class")),
            splits=_csv_values(qp.get("split")),
            buckets=_csv_values(qp.get("bucket")),
            decisions=_csv_values(qp.get("decision")),
            min_u=_float("min_u"),
            max_u=_float("max_u"),
            q=(qp.get("q") or "").strip() or None,
        )

    def active(self) -> bool:
        return bool(self.classes or self.splits or self.buckets or self.decisions or self.q
                    or self.min_u is not None or self.max_u is not None)

    def mask(self, s: pd.DataFrame) -> np.ndarray:
        m = np.ones(len(s), dtype=bool)
        if self.classes:
            m &= s["given_label_name"].isin(self.classes).to_numpy()
        if self.splits:
            m &= s["split"].isin(self.splits).to_numpy()
        if self.buckets:
            m &= s["route_bucket"].isin(self.buckets).to_numpy()
        if self.decisions:
            m &= s["decision_status"].isin(self.decisions).to_numpy()
        if self.min_u is not None:
            m &= (s["u_rrf"].fillna(-1.0) >= self.min_u).to_numpy()
        if self.max_u is not None:
            m &= (s["u_rrf"].fillna(2.0) <= self.max_u).to_numpy()
        if self.q:
            q = self.q.casefold()
            if q.isdigit():
                m &= ((s["sample_id"].astype(str) == q) | s["text"].str.casefold().str.contains(q, regex=False)).to_numpy()
            else:
                m &= s["text"].str.casefold().str.contains(q, regex=False).to_numpy()
        return m

    def apply(self, s: pd.DataFrame) -> pd.DataFrame:
        return s.loc[self.mask(s)] if self.active() else s


MAX_PAGE_SIZE = 500


def paginate(df: pd.DataFrame, *, page: int, page_size: int, sort: Optional[str], order: str,
             allowed_sort: Iterable[str], default_sort: Optional[str] = None, default_order: str = "desc") -> Tuple[pd.DataFrame, int]:
    if page < 1:
        raise HTTPException(422, "page starts at 1.")
    if not 1 <= page_size <= MAX_PAGE_SIZE:
        raise HTTPException(422, f"page_size must be between 1 and {MAX_PAGE_SIZE}.")
    allowed = list(allowed_sort)
    key = sort or default_sort
    if key is not None:
        if key not in allowed:
            raise HTTPException(422, f"Cannot sort by {key!r}; choose one of {allowed}.")
        ascending = (order or (default_order if sort is None else "asc")).lower() == "asc"
        df = df.sort_values(key, ascending=ascending, kind="mergesort", na_position="last")
    total = int(len(df))
    start = (page - 1) * page_size
    return df.iloc[start : start + page_size], total


def stratified_sample(df: pd.DataFrame, max_points: int, keep_mask: np.ndarray, by: str, seed: int = 0) -> pd.DataFrame:
    """At most ``max_points`` rows: every row in ``keep_mask`` plus a per-group proportional sample of the rest."""
    if len(df) <= max_points:
        return df
    keep = df.loc[keep_mask]
    rest = df.loc[~keep_mask]
    budget = max(max_points - len(keep), 0)
    if budget == 0 or rest.empty:
        return keep.head(max_points) if len(keep) > max_points else keep
    frac = budget / len(rest)
    parts = [g.sample(n=max(1, int(round(len(g) * frac))), random_state=seed) if len(g) else g for _, g in rest.groupby(by, sort=True)]
    sampled = pd.concat(parts) if parts else rest.head(0)
    return pd.concat([keep, sampled.head(budget)]).sort_index()
