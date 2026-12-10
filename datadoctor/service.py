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
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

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
TOO_RARE_BUCKET = "too_rare_to_score"
MIN_CLASS_SIZE = universal.MIN_CLASS_SIZE  # classes with fewer train rows are not scored
MAX_OOF_FOLDS = 5
TINY_DATASET_ROWS = 200        # below this, scores are flagged as noisy
LLM_MAX_CLASSES = 50           # above this, the LLM judge is disabled
LLM_REFERENCE_CLASSES = 20     # above this, each prompt carries only the nearest classes' references
SIZE_GUARD_ROWS = 3000         # DD8: larger uncached audits ask before running
QUICK_AUDIT_ROWS = 2000
EMBED_CHUNK_ROWS = 4096        # extraction checkpoint size (resume after interruption)
UMAP_MIN_ROWS = 15
PROFILES = {
    "english": ("minilm_l6", "bge_small"),
    "multilingual": ("multilingual_minilm_l12", "multilingual_e5_small"),
}
# Rows/second used for the size-guard estimate until this machine has measured runs.
DEFAULT_EMBED_ROWS_PER_S = {
    "minilm_l6": 150.0,
    "bge_small": 60.0,
    "multilingual_minilm_l12": 60.0,
    "multilingual_e5_small": 60.0,
    "tfidf_svd384": 2000.0,
}
MODEL_LOAD_S = 10.0
LIVE_LLM_PROVIDERS = frozenset({"groq", "gemini"})
NOT_JUDGED_PREFIX = "Not judged"  # rationale of a routed row the live judge could not reach (limit hit)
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
    "budget",
    "write",
    "report",
)

ProgressCallback = Callable[[str, float, str], None]
Mode = Literal["real-use", "benchmark"]


# A user-facing problem with the input or the settings (never a bug). The same
# class as the input layer's error, so callers catch one exception type.
AuditError = InputError


class LiveLLMUnavailableForPrebuiltRun(AuditError):
    """A prebuilt demo run has no input file or column mapping, so it cannot be re-run with a live LLM judge."""

    code = "live_llm_unavailable_for_prebuilt_run"


PREBUILT_LIVE_MESSAGE = (
    "This is a prebuilt demo run: it was built from a fixed dataset and has no uploaded file to send to a live LLM judge. "
    "To try a live judge, upload your own file on Data Intake."
)


def run_is_prebuilt(run: Dict[str, Any]) -> bool:
    """True for demo runs built by scripts/build_demo.py (no column mapping, no input file to re-audit)."""
    return bool(run.get("demo")) or not run.get("column_mapping")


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
    # "text" (default), "tabular" (no text column: feature columns only) or "text_tabular" (text plus features).
    mode: str = "text"
    # Feature columns for the tabular modes; None = every usable column that is not a role column.
    feature_cols: Optional[List[str]] = None
    # Merge labels that differ only by case/spacing ("Positive", "positive "); False undoes the merge.
    merge_label_variants: bool = True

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
    # Which rows the LLM judge sees. "disagreement" is the research router (rows where the views disagree);
    # "top_b" also fills the unused budget with the most suspicious review-queue rows (see router/budget_fill.py).
    llm_selection: Literal["disagreement", "top_b"] = "disagreement"

    def validate(self) -> None:
        if self.llm_selection not in ("disagreement", "top_b"):
            raise AuditError(f"Unknown llm_selection {self.llm_selection!r}: use 'disagreement' or 'top_b'.")
        if self.mode not in ("real-use", "benchmark"):
            raise AuditError(f"Unknown mode {self.mode!r}: use 'real-use' or 'benchmark'.")
        if self.llm_provider not in LLM_PROVIDERS:
            raise AuditError(f"Unknown LLM provider {self.llm_provider!r}: choose one of {sorted(LLM_PROVIDERS)}.")
        if self.max_rows is not None and self.max_rows < 1:
            raise AuditError("max_rows must be a positive number of rows.")
        if not 0.0 <= self.budget_cap_fraction <= 1.0:
            raise AuditError("budget_cap_fraction must be between 0 and 1.")

    @property
    def profile(self) -> str:
        for name, pair in PROFILES.items():
            if (self.backbone_a, self.backbone_b) == pair:
                return name
        return "custom"


def settings_for_profile(profile: str = "english", **kwargs: Any) -> AuditSettings:
    """AuditSettings with the backbone pair of a named profile (english | multilingual)."""
    if profile not in PROFILES:
        raise AuditError(f"Unknown profile {profile!r}; choose one of {sorted(PROFILES)}.")
    a, b = PROFILES[profile]
    return AuditSettings(backbone_a=a, backbone_b=b, **kwargs)


def _noop_progress(stage: str, fraction: float, message: str) -> None:
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def settings_record(settings: "AuditSettings") -> Dict[str, Any]:
    """Settings as hashed into run ids and written to run.json: a field added later is left out at its default,
    so existing run ids and run files do not change."""
    data = asdict(settings)
    if data.get("llm_selection") == "disagreement":
        data.pop("llm_selection", None)
    return data


_MAPPING_DEFAULTS = {"mode": "text", "feature_cols": None, "merge_label_variants": True}


def _mapping_for_hash(mapping: ColumnMapping) -> Dict[str, Any]:
    """The mapping as hashed into run ids: fields added later are left out at their defaults (ids stay stable)."""
    data = asdict(mapping)
    for key, default in _MAPPING_DEFAULTS.items():
        if data.get(key) == default:
            data.pop(key, None)
    return data


def compute_run_id(input_sha256: str, mapping: ColumnMapping, settings: AuditSettings) -> str:
    """Short, filesystem-safe hash of (input content, column mapping, settings, version)."""
    payload = json.dumps(
        {
            "input_sha256": input_sha256,
            "mapping": _mapping_for_hash(mapping),
            "settings": settings_record(settings),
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


def _embedding_cache_target(artifact: DatasetArtifact, backbone_id: str, cache_dir: Path, namespace: str, model_revision: str):
    from datadoctor.extractors.text import text_cache_metadata

    texts = [str(t) for t in artifact.raw_references]
    fit_mask = artifact.train_mask if backbone_id == "tfidf_svd384" else None
    path = content_cache_path(
        artifact.sha1_hashes, backbone_id, cache_dir, namespace, fit_scope="fit=train" if fit_mask is not None else None
    )
    metadata = text_cache_metadata(texts, backbone_id, model_revision=model_revision, fit_mask=fit_mask)
    return texts, fit_mask, path, metadata


def _cache_is_valid(path: Path, metadata: Dict[str, Any]) -> bool:
    sidecar = path.with_suffix(path.suffix + ".json")
    if not path.exists() or not sidecar.exists():
        return False
    try:
        return json.loads(sidecar.read_text(encoding="utf-8")) == metadata
    except (OSError, json.JSONDecodeError):
        return False


def _partial_dir(path: Path) -> Path:
    return path.with_name(path.stem + ".partial")


def _extract_chunked(
    texts: List[str],
    backbone_id: str,
    path: Path,
    metadata: Dict[str, Any],
    model_revision: str,
    progress: Optional[Callable[[float, str], None]],
    chunk_stats: Optional[Dict[str, int]],
) -> np.ndarray:
    """Extract in checkpointed chunks under ``<cache>.partial/`` so a restart resumes."""
    partial = _partial_dir(path)
    expected = {"metadata": metadata, "chunk_rows": EMBED_CHUNK_ROWS, "n_rows": len(texts)}
    manifest = partial / "manifest.json"
    if partial.exists():
        try:
            if json.loads(manifest.read_text(encoding="utf-8")) != expected:
                raise ValueError("stale")
        except (OSError, ValueError, json.JSONDecodeError):
            shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(manifest, json.dumps(expected, sort_keys=True))
    n_chunks = (len(texts) + EMBED_CHUNK_ROWS - 1) // EMBED_CHUNK_ROWS
    parts: List[np.ndarray] = []
    resumed = 0
    for i in range(n_chunks):
        chunk_texts = texts[i * EMBED_CHUNK_ROWS : (i + 1) * EMBED_CHUNK_ROWS]
        chunk_path = partial / f"chunk_{i:05d}.npy"
        emb: Optional[np.ndarray] = None
        if chunk_path.exists():
            try:
                emb = np.load(chunk_path)
                if emb.shape[0] != len(chunk_texts):
                    emb = None
                else:
                    resumed += 1
            except (OSError, ValueError):
                emb = None
        if emb is None:
            emb = np.asarray(_extract(chunk_texts, backbone_id, fit_mask=None, model_revision=model_revision), dtype=np.float32)
            tmp = chunk_path.with_name(f".{chunk_path.name}.{os.getpid()}.tmp.npy")
            np.save(tmp, emb)
            os.replace(tmp, chunk_path)
        parts.append(emb)
        if progress is not None:
            progress((i + 1) / n_chunks, f"{min((i + 1) * EMBED_CHUNK_ROWS, len(texts))}/{len(texts)} texts")
    if chunk_stats is not None:
        chunk_stats.update({"chunks": n_chunks, "resumed_chunks": resumed})
    return np.concatenate(parts, axis=0)


def get_text_embeddings(
    artifact: DatasetArtifact,
    backbone_id: str,
    cache_dir: Path,
    *,
    namespace: str = "user_text",
    model_revision: str = "main",
    cache_stats: Optional[dict] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    chunk_stats: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """Load embeddings from the shared content-keyed cache, extracting only on a miss.

    Large extractions are checkpointed in chunks and resume after an interruption.
    """
    from datadoctor.extractors.cache import load_cached_embeddings, record_cache_access, save_cached_embeddings

    texts, fit_mask, path, metadata = _embedding_cache_target(artifact, backbone_id, Path(cache_dir), namespace, model_revision)
    if path.exists():
        try:
            emb = load_cached_embeddings(path, expected_metadata=metadata)
            record_cache_access(cache_stats, backbone_id, "hit")
            return emb
        except ValueError as exc:
            logger.warning("Ignoring invalid embedding cache %s: %s", path, exc)
    record_cache_access(cache_stats, backbone_id, "miss")
    if fit_mask is not None or len(texts) <= EMBED_CHUNK_ROWS:
        emb = _extract(texts, backbone_id, fit_mask=fit_mask, model_revision=model_revision)
    else:
        emb = _extract_chunked(texts, backbone_id, path, metadata, model_revision, progress, chunk_stats)
    save_cached_embeddings(path, emb, metadata=metadata)
    shutil.rmtree(_partial_dir(path), ignore_errors=True)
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
    mapping = ColumnMapping(text_col=s.text_col or "", label_col=s.label_col, split_col=s.split_col, id_col=s.id_col,
                            mode="tabular" if s.mode == "tabular" else "text")
    for key, value in overrides.items():
        if value is not None:
            setattr(mapping, key, value)
    if not mapping.text_col and mapping.mode != "tabular":
        raise AuditError(
            "No text column found. Choose the column that holds the text, or use a file with feature columns "
            "and a label column (tabular mode)."
        )
    return mapping


TABULAR_MODES = ("tabular", "text_tabular")
MODE_LABELS = {"text": "Text", "tabular": "Tabular", "text_tabular": "Text + tabular"}


def _unsupported_report(inspection: FileInspection, mapping: ColumnMapping, code: str, reason: str) -> ValidationReport:
    n = int(len(inspection.dataframe))
    report = ValidationReport(
        rows_read=n, rows_kept=n, encoding=inspection.encoding, has_labels=bool(mapping.label_col),
        can_audit_labels=False, blocking_reason=reason, blocking_code=code, hygiene_only_available=False,
        quality_scan_available=n >= 5 and len(inspection.dataframe.columns) >= 1, mode=mapping.mode,
        header_row=inspection.details.get("header"), warnings=list(inspection.warnings),
    )
    return report


def _continuous_message(column: str) -> str:
    return (
        f"The only candidate for a label is {column!r}, which is a continuous number (a measurement or amount), "
        "not a set of classes. DataDoctor audits class labels, so it cannot check a regression target. "
        "Choose a column with a small set of categories as the label, or run a data-quality scan."
    )


def _feature_columns(inspection: FileInspection, mapping: ColumnMapping) -> List[str]:
    roles = {mapping.label_col, mapping.split_col, mapping.id_col, mapping.true_label_col, mapping.text_col, *(mapping.text_join or [])}
    if mapping.feature_cols is not None:
        missing = [c for c in mapping.feature_cols if c not in inspection.dataframe.columns]
        if missing:
            raise AuditError(f"Feature column(s) {missing} are not in the file. Available columns: {list(map(str, inspection.dataframe.columns))}")
        return [c for c in mapping.feature_cols if c not in roles]
    kinds = inspection.suggestion.kinds
    return [str(c) for c in inspection.dataframe.columns if kinds.get(str(c)) in ("numeric", "categorical") and str(c) not in roles]


def _has_text(inspection: FileInspection, mapping: ColumnMapping) -> bool:
    cols = set(map(str, inspection.dataframe.columns))
    if mapping.text_join:
        return all(c in cols for c in mapping.text_join)
    return bool(mapping.text_col) and mapping.text_col in cols


def _precheck(inspection: FileInspection, mapping: ColumnMapping) -> Optional[ValidationReport]:
    """Explain, instead of failing, a file with nothing the audit can use."""
    s = inspection.suggestion
    if mapping.mode not in ("text", *TABULAR_MODES):
        raise AuditError(f"Unknown input mode {mapping.mode!r}: use 'text', 'tabular' or 'text_tabular'.")
    has_text = _has_text(inspection, mapping)
    if mapping.mode in ("text", "text_tabular") and not has_text:
        if mapping.mode == "text" and s.image_cols and not s.feature_cols:
            return _unsupported_report(inspection, mapping, "image_paths",
                f"The file points to image files (column {s.image_cols[0]!r}) but contains no text or numeric columns. "
                "DataDoctor audits text and tabular labels, so it cannot check labels on images.")
        if not mapping.label_col and s.continuous_target:
            return _unsupported_report(inspection, mapping, "continuous_target", _continuous_message(s.continuous_target))
        if not mapping.label_col:
            return _unsupported_report(inspection, mapping, "no_label",
                "No label column was found, so labels cannot be audited. This is a data-quality scan candidate: "
                "it profiles the columns, flags constant and ID-like columns, duplicates, outliers and sign anomalies.")
        return _unsupported_report(inspection, mapping, "no_text_or_features",
            "No text column was chosen. Choose the column that holds the text, or switch to tabular mode to audit "
            "the labels from the other columns.")
    if not mapping.label_col and s.continuous_target:
        return _unsupported_report(inspection, mapping, "continuous_target", _continuous_message(s.continuous_target))
    if not mapping.label_col:
        if mapping.mode == "tabular" or not has_text:
            return _unsupported_report(inspection, mapping, "no_label",
                "No label column was found, so labels cannot be audited. A data-quality scan can still profile the "
                "columns and flag duplicates, outliers and sign anomalies.")
        return None
    if mapping.mode in TABULAR_MODES:
        from datadoctor import tabular

        cols = _feature_columns(inspection, mapping)
        numeric, categorical, _, _ = tabular.split_feature_types(inspection.dataframe, cols)
        if not numeric and not categorical:
            return _unsupported_report(inspection, mapping, "no_text_or_features",
                "No usable feature columns: the other columns are constant, IDs, dates, URLs or have too many "
                "categories. There is nothing to compare the labels against.")
    return None


def _prepare(inspection: FileInspection, mapping: ColumnMapping, settings: AuditSettings, *, true_label_col: Optional[str]):
    """Clean the frame under a mapping. Returns (frame, report, feature columns used or None)."""
    from datadoctor import tabular

    df = inspection.dataframe
    text_col, join = mapping.text_col, mapping.text_join
    feature_cols: Optional[List[str]] = None
    if mapping.mode in TABULAR_MODES:
        feature_cols = _feature_columns(inspection, mapping)
        if mapping.mode == "tabular":
            df = df.copy()
            df[tabular.ROW_TEXT_COL] = tabular.serialise_rows(df, feature_cols)
            text_col, join = tabular.ROW_TEXT_COL, None
    frame, report = universal.prepare_labelled_frame(
        df, text_col, mapping.label_col, split_col=mapping.split_col, id_col=mapping.id_col, true_label_col=true_label_col,
        encoding=inspection.encoding, backbone_id=settings.backbone_a, join_text_cols=join,
        merge_label_variants=mapping.merge_label_variants,
        count_tokens=mapping.mode != "tabular",
    )
    report.mode = mapping.mode
    report.warnings = list(inspection.warnings) + report.warnings
    report.header_row = inspection.details.get("header")
    if feature_cols is not None:
        numeric, categorical, dropped, notes = tabular.split_feature_types(frame, feature_cols)
        report.feature_cols = numeric + categorical
        report.feature_notes = notes
        if mapping.mode == "tabular":
            report.text_columns = list(feature_cols)
            report.language = {}
            report.warnings = [w for w in report.warnings if "do not look English" not in w]
    return frame, report, feature_cols


def validate_input(inspection: FileInspection, mapping: ColumnMapping, settings: Optional[AuditSettings] = None) -> ValidationReport:
    """The validation report shown before a run (rows dropped, classes, ids, long texts, encoding).

    Never raises for data problems: a file that cannot be audited gets ``can_audit_labels=False``, a stable
    ``blocking_code`` and a plain-language ``blocking_reason``.
    """
    settings = settings or AuditSettings()
    blocked = _precheck(inspection, mapping)
    if blocked is not None:
        return blocked
    _, report, _ = _prepare(inspection, mapping, settings,
                            true_label_col=mapping.true_label_col if settings.mode == "benchmark" else None)
    return report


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
    blocked = _precheck(inspection, mapping)
    if blocked is not None:
        raise AuditError(blocked.blocking_reason or "This file cannot be audited.")
    df, report, feature_cols = _prepare(inspection, mapping, settings, true_label_col=true_label_col)
    if not report.can_audit_labels:
        raise AuditError(report.blocking_reason or "This file cannot be audited.")
    if settings.max_rows is not None and len(df) > settings.max_rows:
        df = _stratified_subsample(df, mapping.label_col, settings.max_rows, settings.seed).reset_index(drop=True)
        report.warnings.append(f"Audited a stratified sample of {len(df)} of {report.rows_kept} rows (max_rows).")

    text_name = mapping.effective_text_col
    if mapping.mode == "tabular":
        from datadoctor import tabular

        text_name = tabular.ROW_TEXT_COL
    try:
        artifact = load_from_dataframe(
            df,
            text_col=text_name,
            label_col=mapping.label_col,
            split_col=universal.SPLIT_COL,
            true_label_col=true_label_col,
            dataset_name=dataset_name or inspection.path.stem,
            seed=settings.seed,
        )
    except (KeyError, ValueError) as exc:
        raise AuditError(str(exc)) from exc
    if feature_cols is not None:
        from datadoctor import tabular

        try:
            feats = tabular.build_features(df, feature_cols, fit_mask=(df[universal.SPLIT_COL] == "train").to_numpy(), seed=settings.seed)
        except ValueError as exc:
            raise AuditError(str(exc)) from exc
        artifact.meta["representation"] = {"mode": mapping.mode, **feats.summary()}
        if mapping.mode == "tabular":
            artifact.embeddings["A"] = feats.matrix_a
            artifact.embeddings["B"] = feats.matrix_b
        else:
            artifact.meta["tabular_matrix_a"] = feats.matrix_a
        report.feature_cols = feats.numeric_cols + feats.categorical_cols
        report.feature_notes = feats.notes
    artifact.meta["source_row"] = df[universal.SOURCE_ROW_COL].to_numpy(dtype=np.int64)
    if mapping.id_col:
        artifact.meta["source_id"] = df[mapping.id_col].astype(str).to_numpy()
    artifact.meta["validation"] = report
    return artifact


# ---------------------------------------------------------------------------
# Size guard (DD8)
# ---------------------------------------------------------------------------


@dataclass
class AuditPlan:
    """What a full audit would cost, shown before it starts."""

    n_rows: int
    backbones: Dict[str, Dict[str, Any]]
    estimated_seconds: float
    estimate_source: str
    needs_choice: bool
    quick_rows: int
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _measured_embedding_rate(backbone: str, role: str, runs_root: Path) -> Optional[float]:
    """Median rows/s of earlier runs on this machine that actually extracted this backbone."""
    rates = []
    if not runs_root.exists():
        return None
    for run_json in runs_root.glob("*/run.json"):
        try:
            run = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if run.get("backbones", {}).get(role) != backbone:
            continue
        if run.get("cache_stats", {}).get(backbone, {}).get("misses", 0) < 1:
            continue
        seconds = run.get("timings_s", {}).get(f"embedding_{role}", 0.0)
        if seconds > 0 and run.get("n_rows"):
            rates.append(run["n_rows"] / seconds)
    return float(np.median(rates)) if rates else None


def plan_audit(
    inspection: FileInspection,
    mapping: ColumnMapping,
    settings: Optional[AuditSettings] = None,
    *,
    cache_dir: Optional[str | Path] = None,
    runs_dir: Optional[str | Path] = None,
    cache_namespace: str = "user_text",
) -> AuditPlan:
    """Size guard: above SIZE_GUARD_ROWS rows without cached embeddings, offer a quick audit.

    The time is an estimate: it uses throughput measured by earlier runs on
    this machine when there are any, and conservative defaults otherwise.
    """
    settings = settings or AuditSettings()
    artifact = load_dataset(inspection, mapping, settings)
    n = int(len(artifact.sample_ids))
    if artifact.meta.get("representation", {}).get("mode") == "tabular":
        return AuditPlan(
            n_rows=n, backbones={}, estimated_seconds=0.0, estimate_source="no text embedding: the features are the representation",
            needs_choice=False, quick_rows=min(QUICK_AUDIT_ROWS, n),
            message="Tabular audit: no embedding model is needed, so it starts immediately.",
        )
    cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    runs_root = Path(runs_dir) if runs_dir is not None else default_runs_dir()
    backbones: Dict[str, Dict[str, Any]] = {}
    seconds = 0.0
    measured = []
    for role, backbone in (("A", settings.backbone_a), ("B", settings.backbone_b)):
        _, _, path, metadata = _embedding_cache_target(artifact, backbone, cache_root, cache_namespace, settings.model_revision)
        cached = _cache_is_valid(path, metadata)
        done = 0
        partial = _partial_dir(path)
        if not cached and partial.exists():
            done = min(n, len(list(partial.glob("chunk_*.npy"))) * EMBED_CHUNK_ROWS)
        rate = _measured_embedding_rate(backbone, role, runs_root)
        measured.append(rate is not None)
        rate = rate or DEFAULT_EMBED_ROWS_PER_S.get(backbone, 50.0)
        rows_left = 0 if cached else n - done
        if rows_left:
            seconds += MODEL_LOAD_S + rows_left / rate
        backbones[role] = {"backbone": backbone, "cached": cached, "rows_already_extracted": done, "rows_per_s": round(rate, 1)}
    if all(measured):
        source = "estimate from earlier runs on this machine"
    elif any(measured):
        source = "estimate (partly measured on this machine, partly default rates)"
    else:
        source = "estimate from default CPU rates (no earlier runs measured)"
    needs_choice = n > SIZE_GUARD_ROWS and not all(b["cached"] for b in backbones.values())
    quick = min(QUICK_AUDIT_ROWS, n)
    if needs_choice:
        message = (
            f"{n:,} rows without cached embeddings: extraction takes about {seconds / 60:.0f} min ({source}). "
            f"Run a quick audit on a stratified {quick:,}-row sample, or the full audit in the background "
            "(it resumes from the cache if interrupted)."
        )
    elif seconds > 0:
        message = f"Embedding extraction takes about {max(1.0, seconds / 60):.0f} min ({source})."
    else:
        message = "Embeddings are cached; the audit needs no extraction."
    return AuditPlan(
        n_rows=n, backbones=backbones, estimated_seconds=round(seconds, 1), estimate_source=source,
        needs_choice=needs_choice, quick_rows=quick, message=message,
    )


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


@dataclass
class AuditResult:
    run_id: str
    run_dir: Path
    reused: bool
    run: Dict[str, Any]


def oof_fold_count(class_counts: Sequence[int]) -> int:
    """``min(5, smallest class count)`` with a floor of 2 (G3)."""
    counts = [int(c) for c in class_counts if int(c) > 0]
    return max(2, min(MAX_OOF_FOLDS, min(counts))) if counts else 2


@dataclass
class ScoringView:
    """The scorable subset of an artifact: train rows of classes with >= MIN_CLASS_SIZE rows.

    ``rows`` indexes the full artifact; ``class_map[k]`` is the full class
    index of scoring class ``k``.
    """

    artifact: DatasetArtifact
    rows: np.ndarray
    class_map: np.ndarray
    rare_classes: Dict[str, int]


def build_scoring_view(artifact: DatasetArtifact) -> ScoringView:
    names = list(artifact.class_names)
    train = artifact.train_mask
    counts = np.bincount(artifact.given_labels[train], minlength=len(names))
    keep_classes = np.flatnonzero(counts >= MIN_CLASS_SIZE)
    rare = {names[c]: int(counts[c]) for c in range(len(names)) if 0 < counts[c] < MIN_CLASS_SIZE}
    if len(keep_classes) < 2:
        raise AuditError(
            f"Not enough data to audit labels: fewer than 2 classes have at least {MIN_CLASS_SIZE} training rows. "
            "A hygiene scan is still possible."
        )
    rows = np.flatnonzero(train & np.isin(artifact.given_labels, keep_classes))
    remap = np.full(len(names), -1, dtype=np.int64)
    remap[keep_classes] = np.arange(len(keep_classes))
    scoring = DatasetArtifact(
        dataset_name=artifact.dataset_name,
        modality="text",
        sample_ids=artifact.sample_ids[rows],
        split=np.full(len(rows), "train", dtype="<U5"),
        raw_references=[artifact.raw_references[i] for i in rows],
        sha1_hashes=artifact.sha1_hashes[rows],
        class_names=[names[c] for c in keep_classes],
        given_labels=remap[artifact.given_labels[rows]],
        embeddings={k: np.asarray(v)[rows] for k, v in artifact.embeddings.items()},
    )
    scoring.validate("loaded")
    return ScoringView(artifact=scoring, rows=rows, class_map=keep_classes.astype(np.int64), rare_classes=rare)


def _coords_2d(embeddings: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    """2D map coordinates: UMAP (cosine, fixed random state); PCA when UMAP is unavailable or N < 15."""
    import warnings as _warnings

    from sklearn.decomposition import PCA

    n = embeddings.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), "none"
    if n < 3:
        out = np.zeros((n, 2), dtype=np.float32)
        out[:, 0] = np.arange(n, dtype=np.float32)
        return out, "trivial"
    data = np.asarray(embeddings, dtype=np.float32)
    if n >= UMAP_MIN_ROWS:
        try:
            import umap

            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                reducer = umap.UMAP(
                    n_components=2, n_neighbors=min(15, n - 1), min_dist=0.1, metric="cosine", random_state=seed
                )
                xy = np.asarray(reducer.fit_transform(data), dtype=np.float32)
            if xy.shape == (n, 2) and np.isfinite(xy).all():
                return xy, "umap"
            logger.warning("UMAP returned non-finite coordinates; falling back to PCA.")
        except ImportError:
            logger.info("umap-learn is not installed; using PCA for map coordinates.")
        except Exception as exc:  # UMAP can fail on degenerate inputs; the map still needs coordinates
            logger.warning("UMAP failed (%s); falling back to PCA.", exc)
    coords = PCA(n_components=2, random_state=seed).fit_transform(data.astype(np.float64))
    return coords.astype(np.float32), "pca"


def _scores_frame(artifact: DatasetArtifact, view: ScoringView, settings: AuditSettings, llm_provider: str,
                  provenance: Optional[Dict[int, Tuple[str, str]]] = None) -> pd.DataFrame:
    """One row per sample of the full artifact; scoring results placed at ``view.rows``."""
    sc = view.artifact
    names = list(artifact.class_names)
    n_total = len(artifact.sample_ids)
    rows = view.rows
    cmap = view.class_map

    def _per_row(values: np.ndarray, fill: Any, dtype: Any) -> np.ndarray:
        out = np.full(n_total, fill, dtype=dtype)
        out[rows] = values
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
    scored = np.zeros(n_total, dtype=bool)
    scored[rows] = True
    df["scored"] = scored

    for key in ("v1", "v2", "v2_B", "v3"):
        df[f"score_{key}"] = _per_row(np.asarray(sc.view_scores[key], dtype=np.float64), np.nan, np.float64)
        df[f"u_{key}"] = _per_row(np.asarray(sc.view_percentiles[key], dtype=np.float64), np.nan, np.float64)
    df["fused_score"] = _per_row(np.asarray(sc.fused_score, dtype=np.float64), np.nan, np.float64)
    df["fused_rank"] = pd.array(_per_row(np.asarray(sc.fused_rank, dtype=np.float64), np.nan, np.float64), dtype="Int64")
    df["u_rrf"] = _per_row(np.asarray(sc.u_rrf, dtype=np.float64), np.nan, np.float64)
    bucket = np.where(artifact.train_mask, TOO_RARE_BUCKET, TEST_SPLIT_BUCKET).astype(object)
    bucket[rows] = np.asarray(sc.route_bucket).astype(object)
    df["route_bucket"] = bucket

    n = sc.n_train
    llm_label = np.asarray(sc.llm_suggested_label if sc.llm_suggested_label is not None else np.full(n, -1), dtype=np.int64)
    llm_conf = np.asarray(sc.llm_confidence if sc.llm_confidence is not None else np.zeros(n), dtype=np.float32)
    llm_rat = list(sc.llm_rationale) if sc.llm_rationale is not None else [""] * n
    llm_called = (np.asarray(sc.route_bucket) == "llm_judge") & (llm_provider != "none") & np.array(
        [(bool(r) and not str(r).startswith(NOT_JUDGED_PREFIX)) or lbl >= 0 for r, lbl in zip(llm_rat, llm_label)], dtype=bool
    )
    llm_source = np.where(llm_called, "live" if llm_provider in LIVE_LLM_PROVIDERS else "mock", "none").astype(object)
    llm_full = np.where(llm_label >= 0, cmap[np.clip(llm_label, 0, None)], -1)

    probs = (np.asarray(sc.oof_probs["A"], dtype=np.float64) + np.asarray(sc.oof_probs["B"], dtype=np.float64)) / 2.0
    probe_full = cmap[probs.argmax(axis=1)]
    use_llm = llm_called & (llm_label >= 0)
    suggested = np.where(use_llm, llm_full, probe_full).astype(np.int64)
    suggestion_conf = np.where(use_llm, llm_conf, probs.max(axis=1)).astype(np.float64)
    suggestion_source = np.where(use_llm, "llm", "probe").astype(object)

    llm_values = _per_row(llm_full.astype(np.float64), np.nan, np.float64)
    llm_values[llm_values < 0] = np.nan
    df["llm_suggested_label"] = pd.array(llm_values, dtype="Int64")
    df["llm_confidence"] = _per_row(np.where(llm_called, llm_conf, np.nan), np.nan, np.float64)
    df["llm_rationale"] = _per_row(np.array(llm_rat, dtype=object), "", object)
    df["llm_source"] = _per_row(llm_source, "none", object)
    if provenance is not None:  # uploads only: where each answer came from ("live", "cached" or "mock") and when
        df["llm_origin"] = _per_row(np.array([provenance.get(i, ("", ""))[0] for i in range(n)], dtype=object), "", object)
        df["llm_answered_at"] = _per_row(np.array([provenance.get(i, ("", ""))[1] for i in range(n)], dtype=object), "", object)
    df["suggested_label"] = pd.array(_per_row(suggested.astype(np.float64), np.nan, np.float64), dtype="Int64")
    df["suggested_label_name"] = [names[int(v)] if pd.notna(v) else "" for v in df["suggested_label"]]
    df["suggestion_source"] = _per_row(suggestion_source, "", object)
    df["suggestion_confidence"] = _per_row(suggestion_conf, np.nan, np.float64)
    # Out-of-fold probability of the given label: 1 - p is the estimated chance the label is wrong (Real-Use estimates).
    df["p_given_label"] = _per_row(probs[np.arange(n), np.asarray(sc.given_labels, dtype=np.int64)], np.nan, np.float64)
    for col in ("route_bucket", "llm_rationale", "llm_source", "suggestion_source", "text", "split", "given_label_name", "suggested_label_name"):
        df[col] = df[col].astype(str)
    return df


BUDGET_FRACTIONS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
HOLDOUT_FRACTION = 0.2  # DD9: internal holdout when the file has no test split


def fix_and_retrain_curve(scores: pd.DataFrame, embeddings_a: np.ndarray, *, seed: int = 42,
                          fractions: Sequence[float] = BUDGET_FRACTIONS) -> Dict[str, Any]:
    """Accuracy of a linear probe retrained after fixing the top-f most suspicious training labels.

    Precomputed at audit time (the API never trains models). Rows are ranked by
    fused score. "accept_suggestions" replaces the reviewed labels with DataDoctor's
    suggestion; in Benchmark mode "oracle_fix" replaces them with the true label.
    Evaluation uses the test split when there is one; otherwise (DD9) a stratified
    holdout of the given labels, which may itself contain errors.
    """
    from sklearn.model_selection import train_test_split

    from datadoctor.evaluation.budget_curve import _fit_and_eval_linear_classifier

    x = np.asarray(embeddings_a, dtype=np.float32)
    given = scores["given_label"].to_numpy(dtype=np.int64)
    has_truth = "true_label" in scores.columns
    truth = scores["true_label"].to_numpy(dtype=np.int64) if has_truth else None
    scored = np.flatnonzero(scores["scored"].to_numpy(dtype=bool))
    test = np.flatnonzero((scores["split"] == "test").to_numpy())
    n_classes = int(max(given.max(initial=0), truth.max(initial=0) if has_truth else 0) + 1)
    if len(test):
        train_idx, eval_idx, evaluation = scored, test, "test_split"
    else:
        counts = np.bincount(given[scored], minlength=n_classes)
        stratify = given[scored] if counts[counts > 0].min(initial=0) >= 2 else None
        n_hold = max(1, int(round(HOLDOUT_FRACTION * len(scored))))
        if len(scored) - n_hold < 2:
            return {"available": False, "reason": "Too few scored rows to hold any out for the retrain check."}
        train_idx, eval_idx = train_test_split(scored, test_size=n_hold, random_state=seed, stratify=stratify)
        evaluation = "holdout_from_your_labels"
    y_eval = truth[eval_idx] if has_truth else given[eval_idx]
    order = train_idx[np.argsort(-scores["fused_score"].to_numpy()[train_idx], kind="mergesort")]
    suggested = scores["suggested_label"].to_numpy(dtype=np.float64, na_value=np.nan)

    def _accuracy(labels: np.ndarray) -> float:
        return float(_fit_and_eval_linear_classifier(x[train_idx], labels[train_idx], x[eval_idx], y_eval, n_classes))

    curves: Dict[str, List[Dict[str, float]]] = {"accept_suggestions": []}
    if has_truth:
        curves["oracle_fix"] = []
    for fraction in fractions:
        k = int(np.floor(float(fraction) * len(train_idx)))
        reviewed = order[:k]
        fixed = given.copy()
        sug = suggested[reviewed]
        ok = ~np.isnan(sug)
        fixed[reviewed[ok]] = sug[ok].astype(np.int64)
        curves["accept_suggestions"].append({"fraction": float(fraction), "k": k, "accuracy": _accuracy(fixed)})
        if has_truth:
            oracle = given.copy()
            oracle[reviewed] = truth[reviewed]
            curves["oracle_fix"].append({"fraction": float(fraction), "k": k, "accuracy": _accuracy(oracle)})
    wording = (
        f"Accuracy on the test split ({len(eval_idx)} rows)" if evaluation == "test_split"
        else f"Accuracy on a holdout from your labels ({len(eval_idx)} rows; it may itself contain errors)"
    )
    if has_truth:
        wording += ", scored against the true labels"
    return {
        "available": True,
        "evaluation": evaluation,
        "wording": wording,
        "n_train": int(len(train_idx)),
        "n_eval": int(len(eval_idx)),
        "probe": "logistic regression on backbone A embeddings",
        "curves": curves,
    }


def _neighbours_frame(view: ScoringView) -> pd.DataFrame:
    """Top-5 neighbours from the backbone-A k-NN index built for V2 (never recomputed)."""
    sc = view.artifact
    knn = sc.knn_cache["A"]
    ids = sc.sample_ids
    labels = sc.given_labels
    names = sc.class_names
    k = min(NEIGHBOURS_PER_SAMPLE, knn.indices.shape[1])
    rows: Dict[str, list] = {k_: [] for k_ in ("sample_id", "rank", "neighbour_id", "similarity", "neighbour_label", "neighbour_label_name")}
    for local in range(len(ids)):
        rank = 0
        for slot in range(k):
            j = int(knn.indices[local, slot])
            if j < 0 or not bool(knn.valid[local, slot]):
                continue
            rank += 1
            rows["sample_id"].append(int(ids[local]))
            rows["rank"].append(rank)
            rows["neighbour_id"].append(int(ids[j]))
            rows["similarity"].append(float(knn.similarities[local, slot]))
            rows["neighbour_label"].append(int(view.class_map[labels[j]]))
            rows["neighbour_label_name"].append(names[int(labels[j])])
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


def _sub_progress(progress_cb: ProgressCallback, stage: str) -> Callable[[float, str], None]:
    """Report progress inside one stage as a fraction of the whole pipeline."""
    position = STAGES.index(stage)

    def report(fraction: float, message: str) -> None:
        progress_cb(stage, (position + min(max(fraction, 0.0), 1.0)) / len(STAGES), message)

    return report


def _rows_per_second(timings: Dict[str, float], n_rows: int, n_scored: int) -> Dict[str, float]:
    """Throughput per stage (P8 performance notes); embedding stages count every row."""
    out: Dict[str, float] = {}
    for stage, seconds in timings.items():
        if stage == "total" or seconds <= 0:
            continue
        rows = n_rows if stage in ("parse", "embedding_A", "embedding_B", "hygiene", "write") else n_scored
        out[stage] = round(rows / seconds, 2)
    return out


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
        # An incomplete earlier attempt, or a live run that stopped at a daily limit and is being completed:
        # reviewer decisions already recorded must survive the rebuild.
        old_reviews = final_dir / "review.sqlite"
        if old_reviews.exists():  # same data, so the same fingerprint: the history is valid for the rebuilt run
            shutil.copy2(old_reviews, staging / "review.sqlite")
        shutil.rmtree(final_dir)
    os.replace(staging, final_dir)


def _write_report_stage(run_dir: Path, run: Dict[str, Any], progress: ProgressCallback, timings: Dict[str, float],
                        t_total: Optional[float] = None) -> None:
    """Write exports/report.* for a run whose run.json is in place, then record the stage's time."""
    _stage(progress, timings, "report", lambda: build_report(run_dir), "Writing the report")
    if t_total is not None:
        timings["total"] = round(time.perf_counter() - t_total, 4)
    run["timings_s"] = timings
    if "performance_rows_per_s" in run:
        run["performance_rows_per_s"] = _rows_per_second(timings, int(run["n_rows"]), int(run.get("n_scored", run["n_rows"])))
    _atomic_write_text(run_dir / "run.json", json.dumps(run, indent=2, default=_json_default))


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
    max_llm_calls: Optional[int] = None,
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
        if (run.get("llm_judge") or {}).get("not_judged"):
            # A live run that stopped at a daily limit: run it again; saved answers come from the cache, so it only
            # makes the calls that are still missing.
            progress("parse", 0.0, "The earlier live run did not judge every routed row; continuing from the saved answers.")
        else:
            progress("write", 1.0, "Identical audit already exists; reusing it.")
            return AuditResult(run_id=run_id, run_dir=runs_root / run_id, reused=True, run=run)

    timings: Dict[str, float] = {}
    artifact = _stage(progress, timings, "parse", lambda: load_dataset(inspection, mapping, settings), "Parsing input")
    validation: ValidationReport = artifact.meta.pop("validation")
    input_info = {
        "file_name": inspection.path.name,
        "path": str(inspection.path.resolve()),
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
        max_llm_calls=max_llm_calls,
        progress_cb=progress,
        timings=timings,
        preview=inspection.dataframe.head(PREVIEW_ROWS),
        llm_provenance=True,  # uploads record whether each LLM answer was live, cached or mock, and when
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
    max_llm_calls: Optional[int] = None,
    progress_cb: Optional[ProgressCallback] = None,
    timings: Optional[Dict[str, float]] = None,
    preview: Optional[pd.DataFrame] = None,
    llm_provenance: bool = False,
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
    if settings.llm_provider in LIVE_LLM_PROVIDERS:
        status = llm_provider_status(settings.llm_provider)
        if not status["available"]:
            raise AuditError(status["reason"])
        if not confirm_live:
            raise AuditError(
                f"The {settings.llm_provider} provider makes live LLM calls and sends the text of the routed rows to it; "
                "pass confirm_live=True (CLI: --confirm-live) to allow them, or use the 'mock' provider."
            )
        _load_provider_key(settings.llm_provider)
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
    chunk_stats: Dict[str, Dict[str, int]] = {}
    final_dir, staging = _prepare_run_dir(runs_root, run_id)
    try:
        for role, backbone in (("A", settings.backbone_a), ("B", settings.backbone_b)):
            if role in artifact.embeddings:
                timings[f"embedding_{role}"] = 0.0
                continue
            stage = f"embedding_{role}"
            chunk_stats[backbone] = {}
            artifact.embeddings[role] = _stage(
                progress,
                timings,
                stage,
                lambda b=backbone, st=stage: get_text_embeddings(
                    artifact, b, cache_root, namespace=cache_namespace, model_revision=settings.model_revision,
                    cache_stats=cache_stats, progress=_sub_progress(progress, st), chunk_stats=chunk_stats[b],
                ),
                f"Embedding with backbone {role} ({backbone})",
            )
        chunk_stats = {k: v for k, v in chunk_stats.items() if v}
        tab_a = artifact.meta.pop("tabular_matrix_a", None)
        if tab_a is not None:
            # Text + tabular: backbone A is the text embedding concatenated with the standardised features
            # (each block scaled to unit length, so neither dominates). Backbone B stays the second text model.
            from datadoctor.tabular import l2_normalise

            artifact.embeddings["A"] = np.hstack([l2_normalise(np.asarray(artifact.embeddings["A"], dtype=np.float32)),
                                                  l2_normalise(tab_a)]).astype(np.float32)

        hygiene_report = _stage(progress, timings, "hygiene", lambda: scan_dataset_hygiene(artifact), "Scanning for duplicates and leakage")

        view = build_scoring_view(artifact)
        sc = view.artifact
        n_scored = sc.n_train
        if view.rare_classes:
            listed = ", ".join(f"{k} ({v})" for k, v in sorted(view.rare_classes.items()))
            warnings.append(
                f"{len(view.rare_classes)} class(es) have fewer than {MIN_CLASS_SIZE} training rows and were not scored: {listed}. "
                f"Their rows are marked '{TOO_RARE_BUCKET}'."
            )
        if n_scored < TINY_DATASET_ROWS:
            warnings.append(
                f"Only {n_scored} labelled rows were scored (fewer than {TINY_DATASET_ROWS}): treat the scores as noisy."
            )
        labels_train = sc.given_labels
        n_classes = len(sc.class_names)
        n_folds = oof_fold_count(np.bincount(labels_train, minlength=n_classes))
        if n_folds < MAX_OOF_FOLDS:
            warnings.append(
                f"The smallest scored class has only {int(np.bincount(labels_train).min())} rows, "
                f"so the out-of-fold probe used {n_folds}-fold cross-validation instead of {MAX_OOF_FOLDS}."
            )
        for role in ("A", "B"):
            sc.oof_probs[role] = _stage(
                progress,
                timings,
                f"oof_{role}",
                lambda r=role: compute_oof_probabilities(
                    sc.embeddings[r], labels_train, n_classes, n_folds=n_folds, seed=settings.seed
                ),
                f"Fitting out-of-fold probe on backbone {role}",
            )
        _, eta_hat = estimate_confident_joint_and_noise_rate(labels_train, sc.oof_probs["A"])
        sc.estimated_noise_rate = float(eta_hat)

        def _views() -> None:
            k_max = max(settings.knn_k_max, settings.knn_k, NEIGHBOURS_PER_SAMPLE)
            for role in ("A", "B"):
                sc.knn_cache[role] = build_knn_index(sc.embeddings[role], sc.sha1_hashes, k_max=k_max)
            sc.view_scores["v1"] = compute_v1_scores(sc)
            sc.view_scores["v2"] = compute_v2_scores(sc, "A", k=settings.knn_k)
            sc.view_scores["v2_B"] = compute_v2_scores(sc, "B", k=settings.knn_k)
            sc.view_scores["v3"] = compute_v3_scores(sc)

        _stage(progress, timings, "views", _views, "Scoring views V1, V2, V3")
        _stage(progress, timings, "fusion", lambda: compute_rrf_fusion(sc, kappa=settings.rrf_kappa), "Fusing view ranks")
        sc.validate("scored")
        _stage(
            progress,
            timings,
            "routing",
            lambda: assign_route_buckets(
                sc,
                budget_cap_fraction=settings.budget_cap_fraction,
                delta_gap=settings.delta_gap,
                recompute_eta_from_confident_joint=False,
                router_mode=settings.router_mode,
                spread_delta=settings.spread_delta,
                min_u_rrf=settings.min_u_rrf,
            ),
            "Routing samples",
        )
        llm_selection_info: Optional[Dict[str, Any]] = None
        if settings.llm_selection == "top_b" and len(sc.class_names) <= LLM_MAX_CLASSES:  # also with no provider, so a later live plan matches
            from datadoctor.router.budget_fill import fill_llm_budget

            llm_selection_info = fill_llm_budget(sc, settings.budget_cap_fraction)
        sc.validate("routed")

        llm_provider = settings.llm_provider
        llm_disabled_reason: Optional[str] = None
        if llm_provider != "none" and n_classes > LLM_MAX_CLASSES:
            llm_disabled_reason = (
                f"The LLM judge is off: {n_classes} classes is more than {LLM_MAX_CLASSES}, "
                "too many to list in one prompt. Routed samples go to human review."
            )
            warnings.append(llm_disabled_reason)
            llm_provider = "none"
        llm_routing: Optional[Dict[str, Any]] = None
        live_client = None
        llm_origin: Dict[int, Tuple[str, str]] = {}
        llm_model_id: Optional[str] = None
        if n_classes <= LLM_MAX_CLASSES:
            from datadoctor.router.llm_judge import plan_llm_judge, run_llm_judge
            from datadoctor.router.sqlite_cache import LLMCacheDB

            policy = settings.degraded_reference_policy if settings.mode == "real-use" else "noref"
            cache_db = None
            if llm_provider != "none":
                cache_db = LLMCacheDB(llm_cache_path) if llm_cache_path is not None else LLMCacheDB()
            plan = plan_llm_judge(
                sc,
                llm_provider if llm_provider != "none" else "mock",
                prompt_mode=settings.prompt_mode,
                degraded_reference_policy=policy,
                cache_db=cache_db,
                max_reference_classes=LLM_REFERENCE_CLASSES,
                check_cache=llm_provider != "none",
            )
            # Recorded so a later live run can be planned exactly (calls after cache hits) without re-running.
            llm_routing = {
                "prompt_mode": settings.prompt_mode,
                "effective_prompt_mode": plan["effective_prompt_mode"],
                "reference_pool_degraded": plan["reference_pool_degraded"],
                "degraded_reference_policy": policy,
                "routed_to_human_queue": plan["routed_to_human_queue"],
                "routed": plan["routed"],
                "keys": [
                    {"sample_id": int(sc.sample_ids[k["train_index"]]), "sample_sha1": k["sample_sha1"], "medoids_hash": k["medoids_hash"]}
                    for k in plan["keys"]
                ],
            }
            if llm_provider in LIVE_LLM_PROVIDERS and max_llm_calls is not None and plan["planned_calls"] > int(max_llm_calls):
                raise AuditError(
                    f"The live LLM judge would make {plan['planned_calls']} calls, more than the {int(max_llm_calls)} confirmed. "
                    "Nothing was sent; plan again and confirm the new count."
                )
        if llm_provider != "none":
            llm_message = f"Asking the LLM judge ({llm_provider})"
            if llm_provider in LIVE_LLM_PROVIDERS:
                llm_message += (
                    f": {plan['planned_calls']} calls planned after {plan['cached']} cache hits, "
                    f"rate limit {plan['max_rpm']:g} per minute"
                )
            judge_kwargs: Dict[str, Any] = {}
            reporter = None
            live_cb = getattr(progress, "live", None)  # set by the API job so the Routing page can show live status
            if llm_provenance or live_cb is not None:
                from datadoctor.live_status import LiveReporter
                from datadoctor.router.llm_config import load_llm_config as _load_cfg

                _model = str(_load_cfg().get("providers", {}).get(llm_provider, {}).get("model_id"))
                llm_model_id = _model
                _names = list(sc.class_names)

                def _row_info(i: int) -> Dict[str, Any]:
                    text = str(sc.raw_references[i])
                    sid = int(sc.sample_ids[i])
                    src = artifact.meta.get("source_id")
                    full = int(np.flatnonzero(artifact.sample_ids == sid)[0]) if src is not None else None
                    return {"sample_id": sid, "source_id": None if src is None else str(src[full]),
                            "text": text if len(text) <= 240 else text[:239] + "…", "given_label": _names[int(sc.given_labels[i])]}

                reporter = LiveReporter(live_cb or (lambda snap: None), provider=llm_provider, model_id=_model,
                                        planned=int(plan["planned_calls"]), routed=int(plan["routed"]), row_info=_row_info)

                def _on_answer(index: int, origin: str, label: str, conf: float, rationale: str, at: str) -> None:
                    llm_origin[index] = (origin, at)
                    reporter.answer(index, origin, label, conf, rationale, at)

                judge_kwargs["on_answer"] = _on_answer
            if llm_provider == "groq":
                from datadoctor.router import live_guard
                from datadoctor.router import llm_judge as _judge_module
                from datadoctor.router.llm_config import TokenBucketRateLimiter, load_llm_config

                pcfg = load_llm_config().get("providers", {}).get("groq", {})
                live_client = live_guard.GuardedLiveClient(
                    "groq",
                    lambda *a, **k: _judge_module._live_completion(*a, **k),  # looked up per call (tests replace it)
                    limits=pcfg.get("limits"),
                    planned_calls=int(plan["planned_calls"]),
                    progress=(lambda f, m, _sub=_sub_progress(progress, "llm"): (_sub(f, m), reporter.push() if reporter else None)[0]),
                    temperature=float(pcfg.get("temperature", 0.0)),
                )
                if reporter is not None:
                    reporter.client = live_client
                # The guarded client does its own request and token throttling.
                judge_kwargs.update(client=live_client, rate_limiter=TokenBucketRateLimiter(0), stop_exception=live_guard.LiveJudgeStopped)
            _stage(
                progress,
                timings,
                "llm",
                lambda: run_llm_judge(
                    sc,
                    provider=llm_provider,
                    prompt_mode=settings.prompt_mode,
                    degraded_reference_policy=policy,
                    cache_db=cache_db,
                    max_reference_classes=LLM_REFERENCE_CLASSES,
                    **judge_kwargs,
                ),
                llm_message,
            )
            if live_client is not None:
                sc.meta.setdefault("llm_judge", {})["live"] = live_client.stats.summary()
            if reporter is not None:
                reporter.push(finished=True, stopped=sc.meta.get("llm_judge", {}).get("stopped_reason"),
                              not_judged=int(sc.meta.get("llm_judge", {}).get("not_judged", 0)))
            stopped = sc.meta.get("llm_judge", {}).get("stopped_reason")
            if stopped:
                n_unjudged = int(sc.meta["llm_judge"].get("not_judged", 0))
                warnings.append(
                    f"{n_unjudged} routed row(s) were not judged: "
                    + ("the free plan's daily limit was reached. " if stopped == "daily_limit" else "the provider kept refusing calls. ")
                    + "They are marked 'not judged' and stay in the review queue. Answers already received are saved; "
                    "run the live judge again later and it continues from them."
                )
            if sc.meta.get("llm_judge", {}).get("reference_pool_degraded"):
                warnings.append("LLM reference pool degraded: at least one class had no trusted reference example.")
            if sc.meta.get("llm_judge", {}).get("reference_classes_per_prompt"):
                warnings.append(
                    f"{n_classes} classes: each LLM prompt shows reference examples for the {LLM_REFERENCE_CLASSES} nearest classes only."
                )
        else:
            timings["llm"] = 0.0

        def _neighbours_coords() -> tuple[pd.DataFrame, pd.DataFrame, str]:
            neighbours = _neighbours_frame(view)
            t_mask = artifact.train_mask
            xy, method = _coords_2d(artifact.embeddings["A"][t_mask], settings.seed)
            coords = pd.DataFrame(
                {"sample_id": artifact.sample_ids[t_mask].astype(np.int64), "x": xy[:, 0], "y": xy[:, 1]}
            )
            return neighbours, coords, method

        neighbours, coords, coords_method = _stage(
            progress, timings, "neighbours_coords", _neighbours_coords, "Saving neighbours and map coordinates"
        )

        scores = _scores_frame(artifact, view, settings, llm_provider, llm_origin if llm_provenance else None)
        budget_curve = _stage(
            progress,
            timings,
            "budget",
            lambda: fix_and_retrain_curve(scores, artifact.embeddings["A"], seed=settings.seed),
            "Measuring the fix-and-retrain curve",
        )

        def _write() -> Dict[str, Any]:
            scores.to_parquet(staging / "scores.parquet", index=False)
            _atomic_write_text(staging / "budget_curve.json", json.dumps(budget_curve, indent=2, default=_json_default))
            neighbours.to_parquet(staging / "neighbours.parquet", index=False)
            coords.to_parquet(staging / "coords.parquet", index=False)
            _hygiene_frame(artifact, hygiene_report).to_csv(staging / "hygiene.csv", index=False)
            (preview if preview is not None else scores[["text", "given_label_name"]].head(PREVIEW_ROWS)).to_csv(
                staging / "input_preview.csv", index=False
            )
            ReviewStore(staging / "review.sqlite")
            train_rows = scores["split"] == "train"
            return {"bucket_counts": scores.loc[train_rows, "route_bucket"].value_counts().to_dict()}

        written = _stage(progress, timings, "write", _write, "Writing run directory")
        timings["total"] = round(time.perf_counter() - t_total, 4)

        judge_meta = dict(sc.meta.get("llm_judge", {}))
        judge_meta.pop("reference_pool", None)
        if llm_disabled_reason:
            judge_meta["disabled_reason"] = llm_disabled_reason
        if llm_provenance and llm_model_id and llm_provider != "none":
            judge_meta["model_id"] = llm_model_id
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
            **({"representation": artifact.meta["representation"]} if "representation" in artifact.meta else {}),
            **({"llm_selection": llm_selection_info} if llm_selection_info else {}),
            "mode": settings.mode,
            "settings": settings_record(settings),
            "profile": settings.profile,
            "backbones": {"A": settings.backbone_a, "B": settings.backbone_b},
            "llm_provider": settings.llm_provider,
            "llm_provider_effective": llm_provider,
            "n_rows": int(len(artifact.sample_ids)),
            "n_train": int(artifact.n_train),
            "n_test": int(artifact.n_test),
            "n_scored": int(n_scored),
            "class_names": list(artifact.class_names),
            "scored_class_names": list(sc.class_names),
            "rare_classes": view.rare_classes,
            "oof_folds": int(n_folds),
            "has_ground_truth": settings.mode == "benchmark" and artifact.true_labels is not None,
            "dataset_fingerprint": dataset_fingerprint(artifact.sha1_hashes.tolist(), list(artifact.class_names)),
            "estimated_noise_rate": float(sc.estimated_noise_rate),
            "router_thresholds": sc.meta.get("router_thresholds", {}),
            "bucket_counts": written["bucket_counts"],
            "llm_judge": judge_meta,
            "llm_routing": llm_routing,
            "coords_method": coords_method,
            "cache_stats": cache_stats,
            "embedding_chunks": chunk_stats,
            "versions": _versions(),
            "timings_s": timings,
            "performance_rows_per_s": _rows_per_second(timings, int(len(artifact.sample_ids)), int(n_scored)),
            "warnings": warnings,
        }
        _atomic_write_text(staging / "run.json", json.dumps(run, indent=2, default=_json_default))
        _write_report_stage(staging, run, progress, timings, t_total)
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
        _write_report_stage(staging, run, progress, timings)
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
    request_id: Optional[str] = None,
) -> int:
    """Append a reviewer decision for one sample to the run's review store.

    ``request_id`` makes the call idempotent: repeating it returns the first decision id.
    """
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
        request_id=request_id,
    )


def list_decisions(run_dir: str | Path, *, latest_only: bool = False) -> List[Dict[str, Any]]:
    from datadoctor.review.store import ReviewStore

    run_dir = Path(run_dir)
    run = load_run(run_dir).run
    return ReviewStore(run_dir / "review.sqlite").decisions(str(run["dataset_fingerprint"]), latest_only=latest_only)


# ---------------------------------------------------------------------------
# LLM in the product (P5)
# ---------------------------------------------------------------------------

LLM_PROVIDER_KEYS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
LLM_PROVIDER_SDKS = {"groq": ("groq", "groq"), "gemini": ("google.generativeai", "google-generativeai")}
EST_INPUT_TOKENS_PER_CALL = 200   # rough planning figures (same as the research LLM eval)
EST_OUTPUT_TOKENS_PER_CALL = 40


def _dotenv_paths() -> List[Path]:
    """Where a .env file may hold API keys: $DATADOCTOR_DOTENV if set, else ./.env and the repo's .env."""
    explicit = os.environ.get("DATADOCTOR_DOTENV")
    if explicit:
        return [Path(explicit)]
    out: List[Path] = []
    for p in (Path.cwd() / ".env", Path(__file__).resolve().parents[1] / ".env"):
        if p not in out:
            out.append(p)
    return out


def _dotenv_value(name: str) -> Optional[str]:
    """A key's value from a .env file. Internal: values are never logged, returned to callers or stored."""
    for path in _dotenv_paths():
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    return None


def _sdk_installed(module: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def llm_provider_status(provider: Optional[str] = None) -> Any:
    """Whether each LLM provider can be used, and why not. Never exposes key values.

    A live provider is available only when its API key is set (environment or
    .env) and its SDK is installed. With ``provider`` given, returns that one
    provider's status; otherwise a list for none, mock, groq and gemini.
    """
    from datadoctor.router.llm_config import load_llm_config

    providers_cfg = load_llm_config().get("providers", {})
    names = [provider] if provider is not None else ["none", "mock", "groq", "gemini"]
    out: List[Dict[str, Any]] = []
    for name in names:
        if name not in LLM_PROVIDERS:
            raise AuditError(f"Unknown LLM provider {name!r}; choose one of {sorted(LLM_PROVIDERS)}.")
        cfg = providers_cfg.get(name, {})
        status: Dict[str, Any] = {
            "provider": name,
            "live": name in LIVE_LLM_PROVIDERS,
            "model_id": cfg.get("model_id"),
            "max_rpm": cfg.get("max_rpm"),
            "key_name": LLM_PROVIDER_KEYS.get(name),
            "key_source": None,
            "available": True,
            "reason": "",
        }
        if name == "none":
            status["reason"] = "No LLM: routed samples stay in the review queue."
        elif name == "mock":
            status["reason"] = "Offline placeholder. Its rationales are labelled 'Mock LLM (placeholder)'."
        else:
            key = LLM_PROVIDER_KEYS[name]
            module, package = LLM_PROVIDER_SDKS[name]
            if os.environ.get(key):
                status["key_source"] = "environment"
            elif _dotenv_value(key):
                status["key_source"] = ".env"
            if status["key_source"] is None:
                status["available"] = False
                status["reason"] = f"Live {name} is off: set {key} in the environment or in a .env file to enable it."
            elif not _sdk_installed(module):
                status["available"] = False
                status["reason"] = f"Live {name} is off: its SDK is not installed (pip install {package}, or the project's [llm] extra)."
            else:
                status["reason"] = f"API key found ({status['key_source']}); rate limit {cfg.get('max_rpm')} requests per minute."
        out.append(status)
    return out[0] if provider is not None else out


def _load_provider_key(provider: str) -> None:
    """Put a .env key into this process's environment for the provider SDK (the value is never shown)."""
    key = LLM_PROVIDER_KEYS.get(provider)
    if key and not os.environ.get(key):
        value = _dotenv_value(key)
        if value:
            os.environ[key] = value


@dataclass
class LLMPlan:
    """What a live LLM run on an existing audit would cost, shown before the user confirms."""

    run_id: str
    provider: str
    available: bool
    reason: str
    model_id: Optional[str]
    max_rpm: float
    n_scored: int
    budget_cap_fraction: float
    routed: int
    judged: int
    cached: int
    planned_calls: int
    estimated_seconds: float
    estimated_virtual_cost_usd: float
    routed_to_human_queue: bool
    message: str
    est_total_tokens: Optional[int] = None
    tokens_per_day: Optional[int] = None
    requests_per_day: Optional[int] = None
    fits_in_one_day: Optional[bool] = None
    days_needed: Optional[int] = None
    day_warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def plan_live_llm(run_dir: str | Path, provider: str, *, llm_cache_path: Optional[str | Path] = None) -> LLMPlan:
    """Plan a live LLM run on an audit: the routed samples, cache hits, calls left and the rate limit. Sends nothing."""
    from datadoctor.router.llm_config import compute_virtual_cost_usd, load_llm_config
    from datadoctor.router.llm_judge import prompt_hash_for
    from datadoctor.router.sqlite_cache import LLMCacheDB

    data = load_run(run_dir)
    run = data.run
    if run_is_prebuilt(run):
        raise LiveLLMUnavailableForPrebuiltRun(PREBUILT_LIVE_MESSAGE)
    if data.scores is None:
        raise AuditError("This is a hygiene-only run (no labels); there is nothing for the LLM judge to check.")
    if provider not in LIVE_LLM_PROVIDERS:
        raise AuditError(f"{provider!r} is not a live provider; choose one of {sorted(LIVE_LLM_PROVIDERS)}.")
    status = llm_provider_status(provider)
    routing = run.get("llm_routing")
    settings = run.get("settings") or {}
    cap = float(settings.get("budget_cap_fraction", 0.02))
    n_scored = int(run.get("n_scored", 0))
    if routing is None:
        reason = (run.get("llm_judge") or {}).get("disabled_reason") or "This run has no LLM routing record; audit the file again."
        return LLMPlan(run["run_id"], provider, False, reason, status.get("model_id"), float(status.get("max_rpm") or 0), n_scored,
                       cap, 0, 0, 0, 0, 0.0, 0.0, False, reason)
    pcfg = load_llm_config().get("providers", {}).get(provider, {})
    model_id = str(pcfg.get("model_id"))
    max_rpm = float(pcfg.get("max_rpm", 0) or 0)
    phash = prompt_hash_for(routing["prompt_mode"], bool(routing["reference_pool_degraded"]), float(pcfg.get("temperature", 0.0)))
    keys = routing.get("keys") or []
    cache_db = LLMCacheDB(llm_cache_path) if llm_cache_path is not None else LLMCacheDB()
    cached = sum(
        cache_db.get(k["sample_sha1"], k["medoids_hash"], model_id, routing["effective_prompt_mode"], prompt_hash=phash) is not None
        for k in keys
    )
    judged = 0 if routing.get("routed_to_human_queue") else len(keys)
    planned = max(judged - cached, 0)
    seconds = 60.0 * planned / max_rpm if max_rpm > 0 else 0.0
    cost = float(compute_virtual_cost_usd(planned * EST_INPUT_TOKENS_PER_CALL, planned * EST_OUTPUT_TOKENS_PER_CALL, pcfg))
    if routing.get("routed_to_human_queue"):
        message = ("The reference pool is degraded and the policy sends routed samples to human review, "
                   "so the live judge would make no calls.")
    else:
        message = (
            f"{judged} of {n_scored} scored rows are routed to the LLM judge (cap {cap * 100:g}%). "
            f"{cached} are already cached for {model_id}, so {planned} live call(s) are planned. "
            f"Rate limit {max_rpm:g} per minute: about {seconds / 60:.1f} min. "
            f"Rough virtual cost ${cost:.4f}."
        )
    extra: Dict[str, Any] = {}
    if provider == "groq" and planned:
        from datadoctor.router.live_guard import live_plan_numbers

        texts = data.scores["text"].astype(str)
        nums = live_plan_numbers("groq", int(planned), len(run.get("class_names") or []), float(texts.str.len().mean()), pcfg.get("limits"))
        seconds = max(seconds, nums["est_seconds"])  # the token limit can bind before the request limit
        extra = {k: nums[k] for k in ("est_total_tokens", "tokens_per_day", "requests_per_day", "fits_in_one_day", "days_needed")}
        extra["day_warning"] = nums["warning"]
        message = (
            f"{judged} of {n_scored} scored rows are routed to the LLM judge (cap {cap * 100:g}%). {cached} are already saved for "
            f"{model_id}, so {planned} live call(s) are planned, sending the text of {planned} row(s) to Groq. "
            f"Free on Groq's free plan, rate-limited: about {nums['est_minutes']:g} min and roughly {nums['est_total_tokens']:,} tokens "
            f"(estimate) against {nums['tokens_per_day']:,} per day."
        )
        if nums["warning"]:
            message += " " + nums["warning"]
    if not status["available"]:
        message = f"{status['reason']} {message}"
    return LLMPlan(run["run_id"], provider, bool(status["available"]), status["reason"], model_id, max_rpm, n_scored, cap,
                   int(routing.get("routed", len(keys))), judged, int(cached), int(planned), round(seconds, 1), round(cost, 6),
                   bool(routing.get("routed_to_human_queue")), message, **extra)


def run_live_llm(
    run_dir: str | Path,
    provider: str,
    *,
    confirm_live: bool = False,
    max_calls: Optional[int] = None,
    runs_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    llm_cache_path: Optional[str | Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> AuditResult:
    """Re-run an audit with a live LLM judge after the user has seen and confirmed the plan.

    The new run has its own run directory (the settings differ). It never makes more
    calls than were planned (or ``max_calls``), and reviewer decisions already
    recorded on the source run are copied across.
    """
    from datadoctor.review.store import ReviewStore

    run_dir = Path(run_dir)
    plan = plan_live_llm(run_dir, provider, llm_cache_path=llm_cache_path)
    if not plan.available:
        raise AuditError(plan.reason)
    if not confirm_live:
        raise AuditError(f"{plan.message} Nothing was sent: confirm to make these calls (CLI: --confirm-live).")
    run = load_run(run_dir).run
    info = run.get("input") or {}
    path = Path(info.get("path") or "")
    if not info.get("path") or not path.exists():
        raise AuditError(f"The input file {info.get('file_name')!r} is no longer where it was audited; audit it again with the live provider.")
    header = (info.get("details") or {}).get("header")
    inspection = inspect_file(path, header=header if isinstance(header, bool) else None)
    if inspection.sha256 != info.get("sha256"):
        raise AuditError(f"{path.name} has changed since it was audited; audit it again with the live provider.")
    settings = AuditSettings(**{**run["settings"], "llm_provider": provider})
    mapping = ColumnMapping(**run["column_mapping"])  # not None: prebuilt runs were refused by plan_live_llm above
    result = run_audit(
        path,
        mapping,
        settings,
        runs_dir=runs_dir if runs_dir is not None else run_dir.parent,
        cache_dir=cache_dir,
        llm_cache_path=llm_cache_path,
        confirm_live=True,
        max_llm_calls=plan.planned_calls if max_calls is None else min(int(max_calls), plan.planned_calls),
        progress_cb=progress_cb,
        inspection=inspection,
    )
    source = ReviewStore(run_dir / "review.sqlite").decisions(str(run["dataset_fingerprint"]))
    if source and not result.reused and result.run.get("dataset_fingerprint") == run["dataset_fingerprint"]:
        target = ReviewStore(result.run_dir / "review.sqlite")
        for d in source:
            note = f"copied from run {run['run_id']} (decision {d['decision_id']})" + (f": {d['note']}" if d.get("note") else "")
            target.add(fingerprint=d["dataset_fingerprint"], sample_id=d["sample_id"], sample_sha1=d["sample_sha1"],
                       original_label=d["original_label"], decision=d["decision"], suggested_label=d["suggested_label"],
                       suggestion_source=d["suggestion_source"], final_label=d["final_label"], reviewer=d["reviewer"],
                       note=note, created_at=d["created_at"])
        build_report(result.run_dir)
    return result


EXPORT_POLICIES = ("reviewed_only", "reviewed_plus_llm_accepted", "reviewed_plus_auto_flag")
# run.json keys copied into audit_log.json so the export records how the run was made.
AUDIT_LOG_RUN_KEYS = (
    "run_id", "created_at", "dataset_name", "input", "column_mapping", "mode", "settings", "profile", "backbones",
    "llm_provider", "llm_provider_effective", "llm_judge", "router_thresholds", "oof_folds", "rare_classes",
    "estimated_noise_rate", "bucket_counts", "class_names", "versions", "warnings",
)


def export_run(run_dir: str | Path, policy: str = "reviewed_only", *, drop_exact_duplicates: bool = False,
               drop_test_leakage: bool = False) -> Dict[str, Path]:
    """Write the corrected dataset, change list, dropped rows and audit log to ``exports/``.

    The input file is never touched. A reviewer decision always overrides an
    auto-applied suggestion; ``policy`` (DD7) only decides which suggestions are
    applied where no reviewer has decided. The report is regenerated afterwards.
    """
    from datadoctor.review.outputs import ExportError, export_corrected

    run_dir = Path(run_dir)
    data = load_run(run_dir)
    if data.scores is None:
        raise AuditError("This is a hygiene-only run (no labels), so there is no corrected dataset to export. "
                         "Its findings are in hygiene.csv and exports/report.html.")
    if policy not in EXPORT_POLICIES:
        raise AuditError(f"Unknown export policy {policy!r}; choose one of {list(EXPORT_POLICIES)}.")
    try:
        result = export_corrected(
            run=data.run,
            scores=data.scores,
            hygiene=data.hygiene,
            decisions=list_decisions(run_dir),
            exports=run_dir / "exports",
            policy=policy,
            drop_exact_duplicates=drop_exact_duplicates,
            drop_test_leakage=drop_test_leakage,
            run_settings_keys=AUDIT_LOG_RUN_KEYS,
        )
    except ExportError as exc:
        raise AuditError(str(exc)) from exc
    files = dict(result.files)
    files.update(build_report(run_dir))
    return files


def build_report(run_dir: str | Path, *, hide_ground_truth: bool = False) -> Dict[str, Path]:
    """Write ``exports/report.html`` (self-contained, offline) and ``exports/report.md``.

    ``hide_ground_truth`` writes ``report_real_use.*`` instead: the same report with
    every ground-truth figure left out (a Benchmark run viewed in Real-Use mode).
    """
    from datadoctor.review.report import build_report_files

    run_dir = Path(run_dir)
    data = load_run(run_dir)
    decisions = list_decisions(run_dir) if data.scores is not None and (run_dir / "review.sqlite").exists() else []
    return build_report_files(run=data.run, scores=data.scores, hygiene=data.hygiene, decisions=decisions,
                              exports=run_dir / "exports", hide_ground_truth=hide_ground_truth)


__all__ = [
    "AuditError",
    "AuditResult",
    "AuditSettings",
    "ColumnMapping",
    "FileInspection",
    "RunData",
    "STAGES",
    "AuditPlan",
    "EXPORT_POLICIES",
    "LLMPlan",
    "llm_provider_status",
    "plan_live_llm",
    "run_live_llm",
    "build_report",
    "build_scoring_view",
    "oof_fold_count",
    "plan_audit",
    "settings_for_profile",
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
