"""Product service layer: one pipeline behind the CLI, the API and the demo builder.

Every audit produces a *run directory* (``runs/<run_id>/``) and every product
surface reads from it.  This module holds no presentation logic, and it is the
only product module that drives the detectors, fusion, router and LLM judge.

Run directory layout::

    runs/<run_id>/
      run.json            settings, input identity, versions, timings, warnings
      input_preview.csv   first 50 parsed rows
      scores.parquet      one row per sample (train rows are scored)
      neighbours.parquet  top-5 backbone-A neighbours per scored sample
      coords.parquet      2D map coordinates per scored sample
      hygiene.csv         HygieneReport rows (+ label names)
      review.sqlite       reviewer decisions for this run
      exports/            corrected data, change list, audit log, report
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from datadoctor import __version__ as DATADOCTOR_VERSION
from datadoctor.io import universal
from datadoctor.io.universal import FileInspection, InputError, ValidationReport
from datadoctor.schema import DatasetArtifact

logger = logging.getLogger(__name__)

RUN_FORMAT_VERSION = 1
PREVIEW_ROWS = 50
NEIGHBOURS_PER_SAMPLE = 5
TEST_SPLIT_BUCKET = "test_split"
LIVE_LLM_PROVIDERS = frozenset({"groq", "gemini"})
LLM_PROVIDERS = frozenset({"none", "mock"}) | LIVE_LLM_PROVIDERS

# Every stage reported through ``progress_cb``, in pipeline order.
STAGES = (
    "parse",
    "embedding_A",
    "embedding_B",
    "hygiene",
    "oof_A",
    "oof_B",
    "views",
    "fusion",
    "routing",
    "llm",
    "neighbours_coords",
    "write",
)

ProgressCallback = Callable[[str, float, str], None]
Mode = Literal["real-use", "benchmark"]


# A user-facing problem with the input or the settings (never a bug). The same
# class as the input layer's error, so callers catch one exception type.
AuditError = InputError


# ---------------------------------------------------------------------------
# Settings and small helpers
# ---------------------------------------------------------------------------


@dataclass
class ColumnMapping:
    """Which input columns hold the text, label, split, id and (benchmark) clean label."""

    text_col: str = "text"
    label_col: Optional[str] = "label"
    split_col: Optional[str] = None
    id_col: Optional[str] = None
    true_label_col: Optional[str] = None
    # Explicit opt-in: audit these columns joined with a space as the text
    # (e.g. ["title", "description"]); text_col is then ignored.
    text_join: Optional[List[str]] = None

    @property
    def effective_text_col(self) -> str:
        return " + ".join(self.text_join) if self.text_join else self.text_col


@dataclass
class AuditSettings:
    """Everything that changes an audit's output. Hashed into ``run_id``."""

    mode: Mode = "real-use"
    backbone_a: str = "minilm_l6"
    backbone_b: str = "bge_small"
    model_revision: str = "main"
    knn_k: int = 15
    knn_k_max: int = 50
    rrf_kappa: int = 60
    router_mode: Literal["pairwise_v1v2", "spread3"] = "pairwise_v1v2"
    budget_cap_fraction: float = 0.02
    delta_gap: float = 0.35
    spread_delta: float = 0.30
    min_u_rrf: float = 0.85
    llm_provider: str = "mock"
    prompt_mode: Literal["blind", "anchored"] = "blind"
    degraded_reference_policy: Literal["noref", "human_queue"] = "noref"
    max_rows: Optional[int] = None
    seed: int = 42

    def validate(self) -> None:
        if self.mode not in ("real-use", "benchmark"):
            raise AuditError(f"Unknown mode {self.mode!r}: use 'real-use' or 'benchmark'.")
        if self.llm_provider not in LLM_PROVIDERS:
            raise AuditError(f"Unknown LLM provider {self.llm_provider!r}: choose one of {sorted(LLM_PROVIDERS)}.")
        if self.max_rows is not None and self.max_rows < 1:
            raise AuditError("max_rows must be a positive number of rows.")
        if not 0.0 <= self.budget_cap_fraction <= 1.0:
            raise AuditError("budget_cap_fraction must be between 0 and 1.")


def _noop_progress(stage: str, fraction: float, message: str) -> None:
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_run_id(input_sha256: str, mapping: ColumnMapping, settings: AuditSettings) -> str:
    """Short, filesystem-safe hash of (input content, column mapping, settings, version)."""
    payload = json.dumps(
        {
            "input_sha256": input_sha256,
            "mapping": asdict(mapping),
            "settings": asdict(settings),
            "datadoctor_version": DATADOCTOR_VERSION,
            "run_format_version": RUN_FORMAT_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def default_runs_dir() -> Path:
    return Path(os.environ.get("DATADOCTOR_RUNS_DIR", "runs"))


def default_cache_dir() -> Path:
    """Shared embedding cache (same resolution order as the research runner)."""
    env = os.environ.get("DATADOCTOR_CACHE_DIR")
    return Path(env).expanduser() if env else Path(".cache") / "embeddings"


def content_cache_path(sha1_hashes: np.ndarray, backbone_id: str, cache_dir: Path, namespace: str,
                       fit_scope: Optional[str] = None) -> Path:
    """Content-keyed embedding cache path.

    Identical scheme to ``benchmarks.runner.providers._content_cache_path`` so
    a product run over the same samples (e.g. the AG News demo) reuses the
    research cache instead of re-extracting.
    """
    digest = hashlib.sha1("|".join(np.asarray(sha1_hashes).tolist()).encode("utf-8")).hexdigest()[:16]
    suffix = f"_{fit_scope}" if fit_scope else ""
    return Path(cache_dir) / f"{namespace}_{digest}_{backbone_id}{suffix}.npy"


def _extract(texts: List[str], backbone_id: str, *, fit_mask: Optional[np.ndarray], model_revision: str) -> np.ndarray:
    """Run a text backbone with no caching. Tests replace this to count calls."""
    from datadoctor.extractors.text import extract_text_embeddings

    return extract_text_embeddings(texts, backbone_id, cache_path=None, fit_mask=fit_mask, model_revision=model_revision)


def get_text_embeddings(
    artifact: DatasetArtifact,
    backbone_id: str,
    cache_dir: Path,
    *,
    namespace: str = "user_text",
    model_revision: str = "main",
    cache_stats: Optional[dict] = None,
) -> np.ndarray:
    """Load embeddings from the shared content-keyed cache, extracting only on a miss."""
    from datadoctor.extractors.cache import load_cached_embeddings, record_cache_access, save_cached_embeddings
    from datadoctor.extractors.text import text_cache_metadata

    texts = [str(t) for t in artifact.raw_references]
    fit_mask = artifact.train_mask if backbone_id == "tfidf_svd384" else None
    path = content_cache_path(
        artifact.sha1_hashes, backbone_id, cache_dir, namespace, fit_scope="fit=train" if fit_mask is not None else None
    )
    metadata = text_cache_metadata(texts, backbone_id, model_revision=model_revision, fit_mask=fit_mask)
    if path.exists():
        try:
            emb = load_cached_embeddings(path, expected_metadata=metadata)
            record_cache_access(cache_stats, backbone_id, "hit")
            return emb
        except ValueError as exc:
            logger.warning("Ignoring invalid embedding cache %s: %s", path, exc)
    record_cache_access(cache_stats, backbone_id, "miss")
    emb = _extract(texts, backbone_id, fit_mask=fit_mask, model_revision=model_revision)
    save_cached_embeddings(path, emb, metadata=metadata)
    # Re-load so a fresh extraction and a cache hit yield bit-identical float16-rounded arrays.
    return load_cached_embeddings(path, expected_metadata=metadata)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serialisable: {type(value)!r}")


def _versions() -> Dict[str, str]:
    import sklearn
    import torch

    versions = {
        "datadoctor": DATADOCTOR_VERSION,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "torch": torch.__version__,
    }
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except ImportError:  # pragma: no cover - transformers is a core dependency
        pass
    return versions


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def inspect_file(path: str | Path, *, header: Optional[bool] = None) -> FileInspection:
    """Detect format, encoding and header row, parse the file and suggest a column mapping (P2).

    ``header`` overrides header-row detection for CSV/TSV (None = detect).
    """
    return universal.inspect_file(path, header=header)


def suggested_mapping(inspection: FileInspection, **overrides: Optional[str]) -> ColumnMapping:
    """The auto-suggested mapping, with any non-None override applied."""
    s = inspection.suggestion
    mapping = ColumnMapping(text_col=s.text_col or "", label_col=s.label_col, split_col=s.split_col, id_col=s.id_col)
    for key, value in overrides.items():
        if value is not None:
            setattr(mapping, key, value)
    if not mapping.text_col:
        raise AuditError("No text column found. Choose the column that holds the text.")
    return mapping


def validate_input(inspection: FileInspection, mapping: ColumnMapping, settings: Optional[AuditSettings] = None) -> ValidationReport:
    """The validation report shown before a run (rows dropped, classes, ids, long texts, encoding)."""
    settings = settings or AuditSettings()
    return universal.validate_mapping(
        inspection,
        mapping.text_col,
        mapping.label_col,
        split_col=mapping.split_col,
        id_col=mapping.id_col,
        true_label_col=mapping.true_label_col if settings.mode == "benchmark" else None,
        backbone_id=settings.backbone_a,
        join_text_cols=mapping.text_join,
    )


def _stratified_subsample(df: pd.DataFrame, label_col: str, max_rows: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    frac = max_rows / len(df)
    sampled = df.groupby(label_col, group_keys=False, sort=False).sample(frac=frac, random_state=seed)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=seed)
    return sampled.sort_index()


def load_dataset(
    inspection: FileInspection,
    mapping: ColumnMapping,
    settings: AuditSettings,
    *,
    dataset_name: Optional[str] = None,
) -> DatasetArtifact:
    """Build a DatasetArtifact from a parsed file and a column mapping.

    Rows with empty text or a missing label are dropped (and reported).
    Without a split column every row is audited (all ``train``; DD9).
    In Real-Use mode the clean-label column is never read.
    The validation report is stored in ``artifact.meta["validation"]``.
    """
    from datadoctor.io.loaders import load_from_dataframe

    if not mapping.label_col:
        raise AuditError("A label column is required to audit labels; use the hygiene-only scan for unlabelled data.")
    true_label_col = mapping.true_label_col if settings.mode == "benchmark" else None
    df, report = universal.prepare_labelled_frame(
        inspection.dataframe,
        mapping.text_col,
        mapping.label_col,
        split_col=mapping.split_col,
        id_col=mapping.id_col,
        true_label_col=true_label_col,
        encoding=inspection.encoding,
        backbone_id=settings.backbone_a,
        join_text_cols=mapping.text_join,
    )
    report.warnings = list(inspection.warnings) + report.warnings
    report.header_row = inspection.details.get("header")
    if not report.can_audit_labels:
        raise AuditError(report.blocking_reason or "This file cannot be audited.")
    if settings.max_rows is not None and len(df) > settings.max_rows:
        df = _stratified_subsample(df, mapping.label_col, settings.max_rows, settings.seed).reset_index(drop=True)
        report.warnings.append(f"Audited a stratified sample of {len(df)} of {report.rows_kept} rows (max_rows).")

    try:
        artifact = load_from_dataframe(
            df,
            text_col=mapping.effective_text_col,
            label_col=mapping.label_col,
            split_col=universal.SPLIT_COL,
            true_label_col=true_label_col,
            dataset_name=dataset_name or inspection.path.stem,
            seed=settings.seed,
        )
    except (KeyError, ValueError) as exc:
        raise AuditError(str(exc)) from exc
    artifact.meta["source_row"] = df[universal.SOURCE_ROW_COL].to_numpy(dtype=np.int64)
    if mapping.id_col:
        artifact.meta["source_id"] = df[mapping.id_col].astype(str).to_numpy()
    artifact.meta["validation"] = report
    return artifact


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


@dataclass
class AuditResult:
    run_id: str
    run_dir: Path
    reused: bool
    run: Dict[str, Any]


def _probe_suggestions(artifact: DatasetArtifact) -> tuple[np.ndarray, np.ndarray]:
    """Argmax and probability of the mean OOF probe (A+B) over train rows."""
    probs = (np.asarray(artifact.oof_probs["A"], dtype=np.float64) + np.asarray(artifact.oof_probs["B"], dtype=np.float64)) / 2.0
    return probs.argmax(axis=1).astype(np.int64), probs.max(axis=1).astype(np.float32)


def _coords_2d(embeddings: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    """2D map coordinates. PCA here; P3 adds UMAP with PCA as the fallback."""
    from sklearn.decomposition import PCA

    n = embeddings.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), "none"
    if n < 3:
        out = np.zeros((n, 2), dtype=np.float32)
        out[:, 0] = np.arange(n, dtype=np.float32)
        return out, "trivial"
    coords = PCA(n_components=2, random_state=seed).fit_transform(np.asarray(embeddings, dtype=np.float64))
    return coords.astype(np.float32), "pca"


def _scores_frame(artifact: DatasetArtifact, settings: AuditSettings) -> pd.DataFrame:
    names = list(artifact.class_names)
    n_total = len(artifact.sample_ids)
    train = artifact.train_mask
    train_idx = np.flatnonzero(train)

    def _per_row(train_values: np.ndarray, fill: Any, dtype: Any) -> np.ndarray:
        out = np.full(n_total, fill, dtype=dtype)
        out[train_idx] = train_values
        return out

    df = pd.DataFrame(
        {
            "sample_id": artifact.sample_ids.astype(np.int64),
            "source_row": np.asarray(artifact.meta.get("source_row", np.arange(n_total)), dtype=np.int64),
        }
    )
    if "source_id" in artifact.meta:
        df["source_id"] = artifact.meta["source_id"]
    df["text"] = [str(t) for t in artifact.raw_references]
    df["split"] = np.asarray(artifact.split).astype(str)
    df["sample_sha1"] = np.asarray(artifact.sha1_hashes).astype(str)
    df["given_label"] = artifact.given_labels.astype(np.int64)
    df["given_label_name"] = [names[int(i)] for i in artifact.given_labels]
    if settings.mode == "benchmark" and artifact.true_labels is not None:
        df["true_label"] = artifact.true_labels.astype(np.int64)
        df["true_label_name"] = [names[int(i)] for i in artifact.true_labels]
        df["is_noisy"] = df["given_label"] != df["true_label"]
    df["scored"] = train

    for key in ("v1", "v2", "v2_B", "v3"):
        df[f"score_{key}"] = _per_row(np.asarray(artifact.view_scores[key], dtype=np.float64), np.nan, np.float64)
        df[f"u_{key}"] = _per_row(np.asarray(artifact.view_percentiles[key], dtype=np.float64), np.nan, np.float64)
    df["fused_score"] = _per_row(np.asarray(artifact.fused_score, dtype=np.float64), np.nan, np.float64)
    df["fused_rank"] = pd.array(_per_row(np.asarray(artifact.fused_rank, dtype=np.float64), np.nan, np.float64), dtype="Int64")
    df["u_rrf"] = _per_row(np.asarray(artifact.u_rrf, dtype=np.float64), np.nan, np.float64)
    df["route_bucket"] = _per_row(np.asarray(artifact.route_bucket).astype(object), TEST_SPLIT_BUCKET, object)

    n_train = artifact.n_train
    llm_label = np.asarray(artifact.llm_suggested_label if artifact.llm_suggested_label is not None else np.full(n_train, -1), dtype=np.int64)
    llm_conf = np.asarray(artifact.llm_confidence if artifact.llm_confidence is not None else np.zeros(n_train), dtype=np.float32)
    llm_rat = list(artifact.llm_rationale) if artifact.llm_rationale is not None else [""] * n_train
    provider = settings.llm_provider
    llm_called = (np.asarray(artifact.route_bucket) == "llm_judge") & (provider != "none") & np.array(
        [bool(r) or lbl >= 0 for r, lbl in zip(llm_rat, llm_label)], dtype=bool
    )
    llm_source = np.where(llm_called, "live" if provider in LIVE_LLM_PROVIDERS else "mock", "none").astype(object)

    probe_label, probe_conf = _probe_suggestions(artifact)
    use_llm = llm_called & (llm_label >= 0)
    suggested = np.where(use_llm, llm_label, probe_label).astype(np.int64)
    suggestion_conf = np.where(use_llm, llm_conf, probe_conf).astype(np.float64)
    suggestion_source = np.where(use_llm, "llm", "probe").astype(object)

    df["llm_suggested_label"] = pd.array(_per_row(np.where(llm_label >= 0, llm_label, -1), -1, np.int64), dtype="Int64").astype("Int64")
    df.loc[df["llm_suggested_label"] < 0, "llm_suggested_label"] = pd.NA
    df["llm_confidence"] = _per_row(np.where(llm_called, llm_conf, np.nan), np.nan, np.float64)
    df["llm_rationale"] = _per_row(np.array(llm_rat, dtype=object), "", object)
    df["llm_source"] = _per_row(llm_source, "none", object)
    df["suggested_label"] = pd.array(_per_row(suggested.astype(np.float64), np.nan, np.float64), dtype="Int64")
    df["suggested_label_name"] = [names[int(v)] if pd.notna(v) else "" for v in df["suggested_label"]]
    df["suggestion_source"] = _per_row(suggestion_source, "", object)
    df["suggestion_confidence"] = _per_row(suggestion_conf, np.nan, np.float64)
    for col in ("route_bucket", "llm_rationale", "llm_source", "suggestion_source", "text", "split", "given_label_name", "suggested_label_name"):
        df[col] = df[col].astype(str)
    return df


def _neighbours_frame(artifact: DatasetArtifact) -> pd.DataFrame:
    """Top-5 neighbours from the backbone-A k-NN index built for V2 (never recomputed)."""
    knn = artifact.knn_cache["A"]
    train_ids = artifact.sample_ids[artifact.train_mask]
    train_labels = artifact.given_labels[artifact.train_mask]
    names = artifact.class_names
    k = min(NEIGHBOURS_PER_SAMPLE, knn.indices.shape[1])
    rows: Dict[str, list] = {k_: [] for k_ in ("sample_id", "rank", "neighbour_id", "similarity", "neighbour_label", "neighbour_label_name")}
    for local in range(len(train_ids)):
        rank = 0
        for slot in range(k):
            j = int(knn.indices[local, slot])
            if j < 0 or not bool(knn.valid[local, slot]):
                continue
            rank += 1
            rows["sample_id"].append(int(train_ids[local]))
            rows["rank"].append(rank)
            rows["neighbour_id"].append(int(train_ids[j]))
            rows["similarity"].append(float(knn.similarities[local, slot]))
            rows["neighbour_label"].append(int(train_labels[j]))
            rows["neighbour_label_name"].append(names[int(train_labels[j])])
    out = pd.DataFrame(rows)
    return out.astype({"sample_id": np.int64, "rank": np.int64, "neighbour_id": np.int64, "similarity": np.float32, "neighbour_label": np.int64})


def _hygiene_frame(artifact: DatasetArtifact, report, *, labelled: bool = True) -> pd.DataFrame:
    """HygieneReport rows plus label names, source rows and text for both samples of each pair."""
    df = report.to_dataframe()
    names = list(artifact.class_names)
    source_row = np.asarray(artifact.meta.get("source_row", np.arange(len(artifact.sample_ids))), dtype=np.int64)
    texts = artifact.raw_references
    for side in ("i", "j"):
        idx = df[side].astype(int).to_numpy()
        if labelled:
            df[f"label_name_{side}"] = [names[int(v)] if 0 <= int(v) < len(names) else "" for v in df[f"label_{side}"]]
        df[f"source_row_{side}"] = source_row[idx] if len(idx) else np.empty(0, dtype=np.int64)
        df[f"text_{side}"] = [str(texts[k]) for k in idx]
    if not labelled:
        df = df.drop(columns=["label_i", "label_j"])
        df = df[df["issue"] != "label_conflict"].reset_index(drop=True)
    return df


def _write_preview(inspection: FileInspection, run_dir: Path) -> None:
    inspection.dataframe.head(PREVIEW_ROWS).to_csv(run_dir / "input_preview.csv", index=False)


def _stage(progress_cb: ProgressCallback, timings: Dict[str, float], stage: str, fn: Callable[[], Any], message: str) -> Any:
    position = STAGES.index(stage)
    progress_cb(stage, position / len(STAGES), message)
    t0 = time.perf_counter()
    result = fn()
    timings[stage] = round(time.perf_counter() - t0, 4)
    progress_cb(stage, (position + 1) / len(STAGES), f"{message} done")
    return result


def _prepare_run_dir(runs_dir: Path, run_id: str) -> tuple[Path, Path]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    final_dir = runs_dir / run_id
    staging = runs_dir / f".staging-{run_id}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "exports").mkdir()
    return final_dir, staging


def _finalise_run_dir(staging: Path, final_dir: Path) -> None:
    if final_dir.exists():
        # Only an incomplete earlier attempt can be here: complete runs are reused, never rebuilt.
        shutil.rmtree(final_dir)
    os.replace(staging, final_dir)


def run_is_complete(run_dir: Path) -> bool:
    path = Path(run_dir) / "run.json"
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status") == "complete"
    except (OSError, json.JSONDecodeError):
        return False


def run_audit(
    path: str | Path,
    mapping: Optional[ColumnMapping] = None,
    settings: Optional[AuditSettings] = None,
    *,
    runs_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    llm_cache_path: Optional[str | Path] = None,
    confirm_live: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
    inspection: Optional[FileInspection] = None,
) -> AuditResult:
    """Audit a labelled file end to end and write its run directory.

    An identical (file, mapping, settings) audit reuses the existing complete run.
    Without a mapping the auto-suggested columns are used.
    """
    settings = settings or AuditSettings()
    settings.validate()
    progress = progress_cb or _noop_progress
    inspection = inspection or inspect_file(path)
    mapping = mapping or suggested_mapping(inspection)
    run_id = compute_run_id(inspection.sha256, mapping, settings)
    runs_root = Path(runs_dir) if runs_dir is not None else default_runs_dir()
    if run_is_complete(runs_root / run_id):
        run = json.loads((runs_root / run_id / "run.json").read_text(encoding="utf-8"))
        progress("write", 1.0, "Identical audit already exists; reusing it.")
        return AuditResult(run_id=run_id, run_dir=runs_root / run_id, reused=True, run=run)

    timings: Dict[str, float] = {}
    artifact = _stage(progress, timings, "parse", lambda: load_dataset(inspection, mapping, settings), "Parsing input")
    validation: ValidationReport = artifact.meta.pop("validation")
    input_info = {
        "file_name": inspection.path.name,
        "sha256": inspection.sha256,
        "format": inspection.format,
        "encoding": inspection.encoding,
        "details": inspection.details,
        "rows_in_file": int(len(inspection.dataframe)),
        "suggestion": inspection.suggestion.to_dict(),
    }
    return run_audit_artifact(
        artifact,
        settings,
        run_id=run_id,
        mapping=mapping,
        input_info=input_info,
        validation=validation.to_dict(),
        warnings=list(validation.warnings),
        runs_dir=runs_root,
        cache_dir=cache_dir,
        llm_cache_path=llm_cache_path,
        confirm_live=confirm_live,
        progress_cb=progress,
        timings=timings,
        preview=inspection.dataframe.head(PREVIEW_ROWS),
    )


def run_audit_artifact(
    artifact: DatasetArtifact,
    settings: AuditSettings,
    *,
    run_id: str,
    mapping: Optional[ColumnMapping] = None,
    input_info: Optional[Dict[str, Any]] = None,
    validation: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    runs_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    cache_namespace: str = "user_text",
    llm_cache_path: Optional[str | Path] = None,
    confirm_live: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
    timings: Optional[Dict[str, float]] = None,
    preview: Optional[pd.DataFrame] = None,
) -> AuditResult:
    """Audit an already-loaded text artifact. Used by ``run_audit`` and the demo builder.

    Embeddings already on the artifact (keys ``A``/``B``) are used as given;
    otherwise they come from the shared content-keyed cache.
    """
    from datadoctor.baselines.cleanlab_wrap import estimate_confident_joint_and_noise_rate
    from datadoctor.detectors.oof_probe import compute_oof_probabilities
    from datadoctor.detectors.v1_self_conf import compute_v1_scores
    from datadoctor.detectors.v2_knn import build_knn_index, compute_v2_scores
    from datadoctor.detectors.v3_cross_probe import compute_v3_scores
    from datadoctor.fusion.rrf import compute_rrf_fusion
    from datadoctor.hygiene.scanner import scan_dataset_hygiene
    from datadoctor.review.store import ReviewStore, dataset_fingerprint
    from datadoctor.router.percentile_router import assign_route_buckets

    settings.validate()
    if artifact.modality != "text":
        raise AuditError("Live audits are text-only.")
    if settings.llm_provider in LIVE_LLM_PROVIDERS and not confirm_live:
        raise AuditError(
            f"The {settings.llm_provider} provider makes paid live LLM calls; pass confirm_live=True "
            "(CLI: --confirm-live) to allow them, or use the 'mock' provider."
        )
    progress = progress_cb or _noop_progress
    timings = timings if timings is not None else {}
    warnings = list(warnings or [])
    runs_root = Path(runs_dir) if runs_dir is not None else default_runs_dir()
    cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    if settings.mode == "real-use":
        artifact.true_labels = None
        artifact.is_noisy = None
    artifact.validate("loaded")
    if artifact.n_train < 2:
        raise AuditError("At least 2 training rows are needed to audit labels.")

    started = datetime.now(timezone.utc)
    t_total = time.perf_counter()
    cache_stats: Dict[str, Dict[str, int]] = {}
    final_dir, staging = _prepare_run_dir(runs_root, run_id)
    try:
        for role, backbone in (("A", settings.backbone_a), ("B", settings.backbone_b)):
            if role in artifact.embeddings:
                timings[f"embedding_{role}"] = 0.0
                continue
            artifact.embeddings[role] = _stage(
                progress,
                timings,
                f"embedding_{role}",
                lambda b=backbone: get_text_embeddings(
                    artifact, b, cache_root, namespace=cache_namespace, model_revision=settings.model_revision, cache_stats=cache_stats
                ),
                f"Embedding with backbone {role} ({backbone})",
            )

        hygiene_report = _stage(progress, timings, "hygiene", lambda: scan_dataset_hygiene(artifact), "Scanning for duplicates and leakage")

        t_mask = artifact.train_mask
        labels_train = artifact.given_labels[t_mask]
        n_classes = len(artifact.class_names)
        for role in ("A", "B"):
            artifact.oof_probs[role] = _stage(
                progress,
                timings,
                f"oof_{role}",
                lambda r=role: compute_oof_probabilities(
                    artifact.embeddings[r][t_mask], labels_train, n_classes, seed=settings.seed
                ),
                f"Fitting out-of-fold probe on backbone {role}",
            )
        _, eta_hat = estimate_confident_joint_and_noise_rate(labels_train, artifact.oof_probs["A"])
        artifact.estimated_noise_rate = float(eta_hat)

        def _views() -> None:
            hashes_train = artifact.sha1_hashes[t_mask]
            k_max = max(settings.knn_k_max, settings.knn_k, NEIGHBOURS_PER_SAMPLE)
            for role in ("A", "B"):
                artifact.knn_cache[role] = build_knn_index(artifact.embeddings[role][t_mask], hashes_train, k_max=k_max)
            artifact.view_scores["v1"] = compute_v1_scores(artifact)
            artifact.view_scores["v2"] = compute_v2_scores(artifact, "A", k=settings.knn_k)
            artifact.view_scores["v2_B"] = compute_v2_scores(artifact, "B", k=settings.knn_k)
            artifact.view_scores["v3"] = compute_v3_scores(artifact)

        _stage(progress, timings, "views", _views, "Scoring views V1, V2, V3")
        _stage(progress, timings, "fusion", lambda: compute_rrf_fusion(artifact, kappa=settings.rrf_kappa), "Fusing view ranks")
        artifact.validate("scored")
        _stage(
            progress,
            timings,
            "routing",
            lambda: assign_route_buckets(
                artifact,
                budget_cap_fraction=settings.budget_cap_fraction,
                delta_gap=settings.delta_gap,
                recompute_eta_from_confident_joint=False,
                router_mode=settings.router_mode,
                spread_delta=settings.spread_delta,
                min_u_rrf=settings.min_u_rrf,
            ),
            "Routing samples",
        )
        artifact.validate("routed")

        if settings.llm_provider != "none":
            from datadoctor.router.llm_judge import run_llm_judge
            from datadoctor.router.sqlite_cache import LLMCacheDB

            policy = settings.degraded_reference_policy if settings.mode == "real-use" else "noref"
            cache_db = LLMCacheDB(llm_cache_path) if llm_cache_path is not None else LLMCacheDB()
            _stage(
                progress,
                timings,
                "llm",
                lambda: run_llm_judge(
                    artifact,
                    provider=settings.llm_provider,
                    prompt_mode=settings.prompt_mode,
                    degraded_reference_policy=policy,
                    cache_db=cache_db,
                ),
                f"Asking the LLM judge ({settings.llm_provider})",
            )
            if artifact.meta.get("llm_judge", {}).get("reference_pool_degraded"):
                warnings.append("LLM reference pool degraded: at least one class had no trusted reference example.")
        else:
            timings["llm"] = 0.0

        def _neighbours_coords() -> tuple[pd.DataFrame, pd.DataFrame, str]:
            neighbours = _neighbours_frame(artifact)
            xy, method = _coords_2d(artifact.embeddings["A"][t_mask], settings.seed)
            coords = pd.DataFrame(
                {"sample_id": artifact.sample_ids[t_mask].astype(np.int64), "x": xy[:, 0], "y": xy[:, 1]}
            )
            return neighbours, coords, method

        neighbours, coords, coords_method = _stage(
            progress, timings, "neighbours_coords", _neighbours_coords, "Saving neighbours and map coordinates"
        )

        def _write() -> Dict[str, Any]:
            scores = _scores_frame(artifact, settings)
            scores.to_parquet(staging / "scores.parquet", index=False)
            neighbours.to_parquet(staging / "neighbours.parquet", index=False)
            coords.to_parquet(staging / "coords.parquet", index=False)
            _hygiene_frame(artifact, hygiene_report).to_csv(staging / "hygiene.csv", index=False)
            (preview if preview is not None else scores[["text", "given_label_name"]].head(PREVIEW_ROWS)).to_csv(
                staging / "input_preview.csv", index=False
            )
            ReviewStore(staging / "review.sqlite")
            return {"bucket_counts": scores.loc[scores["scored"], "route_bucket"].value_counts().to_dict()}

        written = _stage(progress, timings, "write", _write, "Writing run directory")
        timings["total"] = round(time.perf_counter() - t_total, 4)

        judge_meta = dict(artifact.meta.get("llm_judge", {}))
        judge_meta.pop("reference_pool", None)
        run = {
            "run_format_version": RUN_FORMAT_VERSION,
            "run_id": run_id,
            "status": "complete",
            "kind": "audit",
            "created_at": started.isoformat(),
            "dataset_name": artifact.dataset_name,
            "input": input_info or {},
            "column_mapping": asdict(mapping) if mapping is not None else None,
            "validation": validation,
            "mode": settings.mode,
            "settings": asdict(settings),
            "backbones": {"A": settings.backbone_a, "B": settings.backbone_b},
            "llm_provider": settings.llm_provider,
            "n_rows": int(len(artifact.sample_ids)),
            "n_train": int(artifact.n_train),
            "n_test": int(artifact.n_test),
            "class_names": list(artifact.class_names),
            "has_ground_truth": settings.mode == "benchmark" and artifact.true_labels is not None,
            "dataset_fingerprint": dataset_fingerprint(artifact.sha1_hashes.tolist(), list(artifact.class_names)),
            "estimated_noise_rate": float(artifact.estimated_noise_rate),
            "router_thresholds": artifact.meta.get("router_thresholds", {}),
            "bucket_counts": written["bucket_counts"],
            "llm_judge": judge_meta,
            "coords_method": coords_method,
            "cache_stats": cache_stats,
            "versions": _versions(),
            "timings_s": timings,
            "warnings": warnings,
        }
        _atomic_write_text(staging / "run.json", json.dumps(run, indent=2, default=_json_default))
        _finalise_run_dir(staging, final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return AuditResult(run_id=run_id, run_dir=final_dir, reused=False, run=run)


def run_hygiene_only(
    path: str | Path,
    text_col: Optional[str] = None,
    *,
    split_col: Optional[str] = None,
    text_join: Optional[List[str]] = None,
    backbone_a: str = "minilm_l6",
    runs_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    inspection: Optional[FileInspection] = None,
) -> AuditResult:
    """Duplicate / near-duplicate / leakage scan without labels (DD5).

    Used for unlabelled files, and offered for labelled files too small to audit.
    """
    from datadoctor.extractors.cache import compute_sha1_hash
    from datadoctor.hygiene.scanner import scan_dataset_hygiene

    progress = progress_cb or _noop_progress
    inspection = inspection or inspect_file(path)
    text_col = text_col or inspection.suggestion.text_col
    if not text_col:
        raise AuditError("No text column found. Choose the column that holds the text.")
    if split_col is None and inspection.suggestion.split_col and inspection.suggestion.label_col is None:
        split_col = inspection.suggestion.split_col
    mapping = ColumnMapping(text_col=text_col, label_col=None, split_col=split_col, text_join=text_join)
    settings = AuditSettings(backbone_a=backbone_a, llm_provider="none")
    run_id = compute_run_id(inspection.sha256, mapping, settings) + "h"
    runs_root = Path(runs_dir) if runs_dir is not None else default_runs_dir()
    if run_is_complete(runs_root / run_id):
        run = json.loads((runs_root / run_id / "run.json").read_text(encoding="utf-8"))
        return AuditResult(run_id=run_id, run_dir=runs_root / run_id, reused=True, run=run)

    timings: Dict[str, float] = {}

    def _parse() -> tuple[pd.DataFrame, ValidationReport]:
        frame, rep = universal.prepare_labelled_frame(
            inspection.dataframe, text_col, None, split_col=split_col, encoding=inspection.encoding, backbone_id=backbone_a,
            join_text_cols=text_join,
        )
        rep.warnings = list(inspection.warnings) + rep.warnings
        rep.header_row = inspection.details.get("header")
        if rep.blocking_reason and rep.blocking_reason.startswith("The split column"):
            raise AuditError(rep.blocking_reason)
        if frame.empty:
            raise AuditError("Every row has empty text; there is nothing to scan.")
        return frame, rep

    df, report = _stage(progress, timings, "parse", _parse, "Parsing input")
    texts = df[mapping.effective_text_col].astype(str).tolist()
    n = len(texts)
    artifact = DatasetArtifact(
        dataset_name=inspection.path.stem,
        modality="text",
        sample_ids=np.arange(n, dtype=np.int64),
        split=df[universal.SPLIT_COL].to_numpy(dtype="<U5"),
        raw_references=texts,
        sha1_hashes=np.array([compute_sha1_hash(t) for t in texts], dtype="<U40"),
        class_names=["(unlabelled)"],
        given_labels=np.zeros(n, dtype=np.int64),
        meta={"source_row": df[universal.SOURCE_ROW_COL].to_numpy(dtype=np.int64)},
    )
    cache_stats: Dict[str, Dict[str, int]] = {}
    cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    final_dir, staging = _prepare_run_dir(runs_root, run_id)
    try:
        artifact.embeddings["A"] = _stage(
            progress, timings, "embedding_A",
            lambda: get_text_embeddings(artifact, backbone_a, cache_root, cache_stats=cache_stats),
            f"Embedding with backbone A ({backbone_a})",
        )
        hygiene_report = _stage(progress, timings, "hygiene", lambda: scan_dataset_hygiene(artifact), "Scanning for duplicates and leakage")
        _hygiene_frame(artifact, hygiene_report, labelled=False).to_csv(staging / "hygiene.csv", index=False)
        _write_preview(inspection, staging)
        progress("write", 1.0, "Hygiene scan complete")
        run = {
            "run_format_version": RUN_FORMAT_VERSION,
            "run_id": run_id,
            "status": "complete",
            "kind": "hygiene_only",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_name": artifact.dataset_name,
            "input": {
                "file_name": inspection.path.name,
                "sha256": inspection.sha256,
                "format": inspection.format,
                "encoding": inspection.encoding,
                "details": inspection.details,
                "rows_in_file": int(len(inspection.dataframe)),
                "suggestion": inspection.suggestion.to_dict(),
            },
            "column_mapping": asdict(mapping),
            "validation": report.to_dict(),
            "mode": "real-use",
            "backbones": {"A": backbone_a},
            "n_rows": int(n),
            "hygiene_summary": {k: v for k, v in hygiene_report.summary.items() if k != "n_label_conflict_pairs"},
            "cache_stats": cache_stats,
            "versions": _versions(),
            "timings_s": timings,
            "warnings": list(report.warnings) + ["No labels used: hygiene-only scan (duplicates, near-duplicates, leakage)."],
        }
        _atomic_write_text(staging / "run.json", json.dumps(run, indent=2, default=_json_default))
        _finalise_run_dir(staging, final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return AuditResult(run_id=run_id, run_dir=final_dir, reused=False, run=run)


NAMED_HYGIENE_DATASETS = ("ag_news",)


def scan_named_dataset_hygiene(
    name: str,
    *,
    subsample: Optional[int] = 500,
    seed: int = 42,
    cache_dir: Optional[str | Path] = None,
    backbone_a: str = "minilm_l6",
):
    """Hygiene scan of a named benchmark dataset (research WP7), train + test.

    ``subsample`` is the stratified train subsample (None or 0 = the full train
    split). Embeddings come from the shared cache under the research
    namespace, so the 20k benchmark subsample reuses the grid's cache.
    Returns ``(artifact, HygieneReport)``.
    """
    from datadoctor.hygiene.scanner import scan_dataset_hygiene

    if name != "ag_news":
        raise AuditError(f"Unknown dataset name {name!r}. Named datasets: {list(NAMED_HYGIENE_DATASETS)}; or pass a file path.")
    from datadoctor.io import loaders

    artifact = loaders.load_ag_news(subsample_train=subsample or None, seed=seed)
    cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    artifact.embeddings["A"] = get_text_embeddings(artifact, backbone_a, cache_root, namespace="ag_news")
    return artifact, scan_dataset_hygiene(artifact)


# ---------------------------------------------------------------------------
# Reading runs and recording decisions
# ---------------------------------------------------------------------------


@dataclass
class RunData:
    run_dir: Path
    run: Dict[str, Any]
    scores: Optional[pd.DataFrame]
    neighbours: Optional[pd.DataFrame]
    coords: Optional[pd.DataFrame]
    hygiene: pd.DataFrame

    @property
    def run_id(self) -> str:
        return str(self.run["run_id"])


def load_run(run_dir: str | Path) -> RunData:
    """Read every table of a complete run directory."""
    run_dir = Path(run_dir)
    if not run_is_complete(run_dir):
        raise AuditError(f"{run_dir} is not a complete DataDoctor run directory.")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    def _parquet(name: str) -> Optional[pd.DataFrame]:
        p = run_dir / name
        return pd.read_parquet(p) if p.exists() else None

    hygiene_path = run_dir / "hygiene.csv"
    hygiene = pd.read_csv(hygiene_path) if hygiene_path.exists() and hygiene_path.stat().st_size > 0 else pd.DataFrame()
    return RunData(
        run_dir=run_dir,
        run=run,
        scores=_parquet("scores.parquet"),
        neighbours=_parquet("neighbours.parquet"),
        coords=_parquet("coords.parquet"),
        hygiene=hygiene,
    )


DECISIONS = ("confirm_original", "accept_suggestion", "custom_label", "dismiss", "skip")


def record_decision(
    run_dir: str | Path,
    sample_id: int,
    decision: str,
    *,
    final_label: Optional[int] = None,
    reviewer: Optional[str] = None,
    note: Optional[str] = None,
) -> int:
    """Append a reviewer decision for one sample to the run's review store."""
    from datadoctor.review.store import ReviewStore

    run_dir = Path(run_dir)
    data = load_run(run_dir)
    if data.scores is None:
        raise AuditError("This run has no label audit (hygiene-only), so there is nothing to review.")
    if decision not in DECISIONS:
        raise AuditError(f"Unknown decision {decision!r}; choose one of {list(DECISIONS)}.")
    match = data.scores.loc[data.scores["sample_id"] == int(sample_id)]
    if match.empty:
        raise AuditError(f"Sample {sample_id} is not part of run {data.run_id}.")
    row = match.iloc[0]
    n_classes = len(data.run["class_names"])
    if final_label is not None and not 0 <= int(final_label) < n_classes:
        raise AuditError(f"final_label must be a class index in [0, {n_classes}).")
    suggested = row.get("suggested_label")
    suggested = None if pd.isna(suggested) else int(suggested)
    source = row.get("suggestion_source") or None
    if decision == "accept_suggestion" and suggested is None:
        raise AuditError(f"Sample {sample_id} has no suggestion to accept.")
    store = ReviewStore(run_dir / "review.sqlite")
    return store.add(
        fingerprint=str(data.run["dataset_fingerprint"]),
        sample_id=int(sample_id),
        sample_sha1=str(row["sample_sha1"]),
        original_label=int(row["given_label"]),
        decision=decision,
        suggested_label=suggested,
        suggestion_source=source,
        final_label=None if final_label is None else int(final_label),
        reviewer=reviewer,
        note=note,
    )


def list_decisions(run_dir: str | Path, *, latest_only: bool = False) -> List[Dict[str, Any]]:
    from datadoctor.review.store import ReviewStore

    run_dir = Path(run_dir)
    run = load_run(run_dir).run
    return ReviewStore(run_dir / "review.sqlite").decisions(str(run["dataset_fingerprint"]), latest_only=latest_only)


def export_run(run_dir: str | Path, policy: str = "reviewed_only", *, drop_exact_duplicates: bool = False,
               drop_test_leakage: bool = False) -> Dict[str, Path]:
    """Write corrected data, change list and audit log to ``exports/`` (implemented in P4)."""
    raise NotImplementedError("export_run is implemented in work package P4.")


def build_report(run_dir: str | Path) -> Dict[str, Path]:
    """Write the human-readable HTML and Markdown report (implemented in P4)."""
    raise NotImplementedError("build_report is implemented in work package P4.")


__all__ = [
    "AuditError",
    "AuditResult",
    "AuditSettings",
    "ColumnMapping",
    "FileInspection",
    "RunData",
    "STAGES",
    "build_report",
    "compute_run_id",
    "content_cache_path",
    "export_run",
    "get_text_embeddings",
    "inspect_file",
    "list_decisions",
    "suggested_mapping",
    "validate_input",
    "load_dataset",
    "load_run",
    "record_decision",
    "run_audit",
    "run_audit_artifact",
    "run_hygiene_only",
    "scan_named_dataset_hygiene",
    "run_is_complete",
]
