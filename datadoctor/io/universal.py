"""Universal input: read any supported labelled-text file into a DataFrame.

Supported (DD4): CSV (delimiter sniffed), TSV, JSONL / JSON records, Excel
(.xlsx), Parquet, and plain text in three layouts: fastText
(``__label__x text``), tab-separated (``label<TAB>text`` or
``text<TAB>label``, auto-detected), and a folder or zip of ``<label>/*.txt``
(optionally ``<split>/<label>/*.txt``).

Every failure is an :class:`InputError` whose message says what is wrong and
how to fix it. Nothing here touches models except the optional tokenizer used
to count over-long texts.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ENCODINGS = ("utf-8", "cp1252", "latin-1")
CSV_DELIMITERS = (",", ";", "\t", "|")
TABULAR_EXTENSIONS = {".csv", ".tsv", ".tab", ".jsonl", ".ndjson", ".json", ".xlsx", ".xlsm", ".parquet", ".pq"}
TEXT_EXTENSIONS = {".txt", ".text", ".ft", ".fasttext"}

SPLIT_VALUES = {
    "train": "train",
    "training": "train",
    "test": "test",
    "testing": "test",
    "val": "test",
    "valid": "test",
    "validation": "test",
    "dev": "test",
}
HELD_OUT_ALIASES = {"val", "valid", "validation", "dev"}
LABEL_NAME_HINTS = (
    "label", "labels", "class", "classes", "category", "categories", "target", "y", "tag", "topic",
    "sentiment", "intent", "annotation", "gold", "given_label",
)
TEXT_NAME_HINTS = ("text", "body", "content", "sentence", "review", "comment", "message", "document", "headline", "title")
ID_NAME_HINTS = ("id", "uid", "guid", "idx", "index", "key", "doc_id", "sample_id", "file")
HEADER_WORDS = {"label", "text", "class", "category", "sentence", "target", "tag", "content", "body"}

MIN_LABELLED_ROWS = 20
MIN_CLASSES = 2
MIN_CLASS_SIZE = 2  # classes smaller than this cannot be scored (P3: too_rare_to_score)
MAX_TOKENS = 256
EXAMPLES_PER_PROBLEM = 3

# Internal column names added by prepare_labelled_frame.
SOURCE_ROW_COL = "__dd_source_row__"
SPLIT_COL = "__dd_split__"


class InputError(ValueError):
    """A problem with the user's file: the message explains it and how to fix it."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ColumnSuggestion:
    text_col: Optional[str] = None
    label_col: Optional[str] = None
    split_col: Optional[str] = None
    id_col: Optional[str] = None
    # Offered, never applied automatically: two adjacent long text columns
    # (e.g. title + description) that the user may choose to join as the text.
    text_join: Optional[List[str]] = None
    # "text" (a text column), "tabular" (no text column: features only) or "none" (nothing auditable found).
    mode: str = "text"
    # Columns usable as tabular features (offered for "tabular" and "text_tabular"), and why others are skipped.
    feature_cols: List[str] = field(default_factory=list)
    excluded_columns: Dict[str, str] = field(default_factory=dict)
    kinds: Dict[str, str] = field(default_factory=dict)
    image_cols: List[str] = field(default_factory=list)
    continuous_target: Optional[str] = None
    reasons: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FileInspection:
    """A parsed input file, before any column mapping is applied."""

    path: Path
    dataframe: pd.DataFrame
    format: str
    encoding: Optional[str]
    sha256: str
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    suggestion: ColumnSuggestion = field(default_factory=ColumnSuggestion)

    @property
    def n_rows(self) -> int:
        return int(len(self.dataframe))

    def summary(self) -> Dict[str, Any]:
        return {
            "file_name": self.path.name,
            "format": self.format,
            "encoding": self.encoding,
            "sha256": self.sha256,
            "rows_read": self.n_rows,
            "columns": [str(c) for c in self.dataframe.columns],
            "details": self.details,
            "suggestion": self.suggestion.to_dict(),
            "warnings": list(self.warnings),
        }


@dataclass
class ValidationReport:
    """What will happen to the file under a column mapping; shown before the run."""

    rows_read: int
    rows_kept: int
    encoding: Optional[str]
    dropped_empty_text: int = 0
    dropped_empty_text_examples: List[Dict[str, Any]] = field(default_factory=list)
    dropped_missing_label: int = 0
    dropped_missing_label_examples: List[Dict[str, Any]] = field(default_factory=list)
    n_classes: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)
    rare_classes: Dict[str, int] = field(default_factory=dict)
    min_class_size: int = MIN_CLASS_SIZE
    duplicate_ids: int = 0
    duplicate_id_examples: List[str] = field(default_factory=list)
    long_texts: int = 0
    max_tokens: int = MAX_TOKENS
    token_count_method: str = "none"
    split_counts: Dict[str, int] = field(default_factory=dict)
    header_row: Optional[bool] = None
    text_columns: List[str] = field(default_factory=list)
    language: Dict[str, Any] = field(default_factory=dict)
    has_labels: bool = True
    can_audit_labels: bool = False
    blocking_reason: Optional[str] = None
    # Stable machine-readable reason: no_label, no_text_or_features, continuous_target, single_class,
    # too_few_rows, too_few_classes, image_paths, bad_split ... (None when auditable).
    blocking_code: Optional[str] = None
    hygiene_only_available: bool = True
    quality_scan_available: bool = True
    warnings: List[str] = field(default_factory=list)
    # "text" | "tabular" | "text_tabular"
    mode: str = "text"
    feature_cols: List[str] = field(default_factory=list)
    feature_notes: List[str] = field(default_factory=list)
    # [{"canonical": "Positive", "variants": [{"value": "positive ", "count": 3}, ...]}]
    label_variants: List[Dict[str, Any]] = field(default_factory=list)
    label_variants_merged: bool = False
    labels_merged_rows: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Low-level readers
# ---------------------------------------------------------------------------


def decode_bytes(raw: bytes) -> Tuple[str, str]:
    """Decode with utf-8 (BOM-aware), then cp1252, then latin-1. Returns (text, encoding)."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8"), "utf-8-sig"
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise InputError("Could not decode the file as text.")  # pragma: no cover - latin-1 decodes any bytes


def _encoding_warning(encoding: Optional[str]) -> List[str]:
    if encoding in (None, "utf-8", "utf-8-sig"):
        return []
    return [f"The file is not UTF-8; it was read as {encoding}. Check that accented characters look right in the preview."]


def _looks_binary(raw: bytes) -> bool:
    sample = raw[:4096]
    return b"\x00" in sample


def sniff_delimiter(text: str, preferred: str = ",") -> str:
    """Pick the delimiter that splits the first lines into the most consistent >1 columns."""
    lines = [ln for ln in text.splitlines()[:60] if ln.strip()]
    if not lines:
        return preferred
    sample = "\n".join(lines)
    best: Tuple[float, int, int, str] | None = None
    for delim in CSV_DELIMITERS:
        try:
            rows = list(csv.reader(io.StringIO(sample), delimiter=delim))
        except csv.Error:
            continue
        counts = [len(r) for r in rows if r]
        if not counts:
            continue
        mode = max(set(counts), key=counts.count)
        if mode < 2:
            continue
        consistency = counts.count(mode) / len(counts)
        score = (consistency, 1 if delim == preferred else 0, mode, delim)
        if best is None or score[:3] > best[:3]:
            best = score
    return best[3] if best is not None else preferred


_NUMBER = re.compile(r"^[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$")
_IDENTIFIER = re.compile(r"^[^\W\d][\w .()/#-]{0,29}$")


def detect_header(text: str, delimiter: str) -> Tuple[bool, str]:
    """Decide whether the first row of a delimited file is a header.

    The heuristic leads: a first row holding a number, a long sentence, or a
    value that recurs in its column below is data. A first row of short,
    distinct, name-like fields is a header. Only when neither applies is
    ``csv.Sniffer().has_header`` consulted (on its own it misreads typical
    text/label files, whose columns are variable-length strings).
    """
    lines = text.splitlines()[:200]
    sample = "\n".join(lines)
    try:
        rows = [r for r in csv.reader(io.StringIO(sample), delimiter=delimiter) if any(f.strip() for f in r)]
    except csv.Error:
        return True, "unreadable sample; assumed a header row"
    if len(rows) < 2:
        return True, "single row; assumed a header row"
    first, rest = [f.strip() for f in rows[0]], rows[1:]
    for j, value in enumerate(first):
        if not value:
            continue
        if _NUMBER.match(value):
            return False, f"first row has a number ({value!r})"
        if len(value) > 50 and len(value.split()) >= 6:
            return False, "first row has a long text value"
        below = [r[j].strip() for r in rest if len(r) > j]
        if below.count(value) >= 2:
            return False, f"first-row value {value!r} repeats in its column"
    if all(_IDENTIFIER.match(v) for v in first if v) and len(set(first)) == len(first):
        return True, "first row holds short, distinct column names"
    try:
        return bool(csv.Sniffer().has_header(sample)), "csv.Sniffer"
    except csv.Error:
        return True, "assumed a header row"


def _read_delimited(text: str, delimiter: str, warnings: List[str], details: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    details = details if details is not None else {}
    override = details.get("header_override")
    if override is None:
        has_header, reason = detect_header(text, delimiter)
    else:
        has_header, reason = bool(override), "set by the user"
    details["header"] = has_header
    details["header_reason"] = reason
    kwargs: Dict[str, Any] = {"sep": delimiter}
    if not has_header:
        kwargs["header"] = None
        warnings.append(f"No header row detected ({reason}); columns were named col_0, col_1, ...")
    try:
        df = pd.read_csv(io.StringIO(text), **kwargs)
    except pd.errors.EmptyDataError as exc:
        raise InputError("The file is empty.") from exc
    except pd.errors.ParserError:
        skipped: List[int] = []

        def _skip(line: List[str]) -> None:
            skipped.append(1)
            return None

        df = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines=_skip, **kwargs)
        warnings.append(
            f"{len(skipped)} malformed line(s) had the wrong number of fields and were skipped. "
            "Quote text that contains the delimiter to keep those rows."
        )
    if not has_header:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    return df


def _read_json(text: str) -> pd.DataFrame:
    stripped = text.lstrip()
    if not stripped:
        raise InputError("The file is empty.")
    if stripped.startswith("["):
        try:
            records = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise InputError(f"The JSON is not valid (line {exc.lineno}): {exc.msg}.") from exc
        return _records_frame(records)
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            return _read_jsonl(text)
        if isinstance(obj, dict):
            lists = [v for v in obj.values() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
            if len(lists) == 1:
                return _records_frame(lists[0])
            return _records_frame([obj])
    raise InputError("JSON input must be a list of records, e.g. [{\"text\": \"...\", \"label\": \"...\"}], or JSON Lines.")


def _read_jsonl(text: str) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    bad: List[int] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad.append(lineno)
            continue
        if isinstance(obj, dict):
            records.append(obj)
        else:
            bad.append(lineno)
    if not records:
        raise InputError("No JSON records found. Each line of a JSONL file must be an object like {\"text\": ..., \"label\": ...}.")
    df = _records_frame(records)
    if bad:
        df.attrs["dd_bad_lines"] = bad
    return df


def _records_frame(records: Any) -> pd.DataFrame:
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise InputError("JSON input must be a non-empty list of objects (one object per sample).")
    return pd.json_normalize(records, max_level=0)


def _read_excel(raw: bytes, warnings: List[str], details: Dict[str, Any]) -> pd.DataFrame:
    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:  # pragma: no cover - openpyxl is a core dependency
        raise InputError("Reading Excel files needs the 'openpyxl' package: pip install openpyxl.") from exc
    try:
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, engine="openpyxl")
    except Exception as exc:  # openpyxl raises its own exception types for damaged workbooks
        raise InputError("Could not read the Excel workbook. Save it as .xlsx (or CSV) and try again.") from exc
    non_empty = {name: df for name, df in sheets.items() if not df.dropna(how="all").empty}
    if not non_empty:
        raise InputError("The Excel workbook has no data.")
    name, df = next(iter(non_empty.items()))
    details["sheet"] = str(name)
    if len(non_empty) > 1:
        warnings.append(f"The workbook has {len(non_empty)} sheets with data; only the first ('{name}') was read.")
    return df


# ---------------------------------------------------------------------------
# Plain-text layouts
# ---------------------------------------------------------------------------


_FASTTEXT_LABEL = re.compile(r"__label__(\S+)")


def _parse_fasttext(lines: Sequence[str], warnings: List[str]) -> pd.DataFrame:
    texts: List[str] = []
    labels: List[Any] = []
    multi = 0
    for line in lines:
        tokens = line.strip().split()
        found = []
        while tokens and tokens[0].startswith("__label__"):
            found.append(tokens.pop(0)[len("__label__"):])
        texts.append(" ".join(tokens))
        labels.append(found[0] if found else np.nan)
        multi += len(found) > 1
    if multi:
        warnings.append(f"{multi} line(s) carry several __label__ tags; the first one is used.")
    return pd.DataFrame({"text": texts, "label": labels})


def _parse_tab_pairs(lines: Sequence[str], warnings: List[str], details: Dict[str, Any]) -> pd.DataFrame:
    rows = [ln.rstrip("\r") for ln in lines]
    first = rows[0].lower().split("\t") if rows else []
    if first and {f.strip() for f in first} <= HEADER_WORDS and len(first) >= 2:
        rows = rows[1:]
        details["header_skipped"] = True
    left: List[Optional[str]] = []
    right: List[Optional[str]] = []
    for row in rows:
        if "\t" in row:
            left.append(row.split("\t", 1)[0].strip())
            right.append(row.rsplit("\t", 1)[1].strip())
        else:
            left.append(None)
            right.append(None)
    lvals = [v for v in left if v]
    rvals = [v for v in right if v]

    def _labelness(values: List[str]) -> Tuple[int, float]:
        return len(set(values)), float(np.mean([len(v) for v in values])) if values else 0.0

    l_card, l_len = _labelness(lvals)
    r_card, r_len = _labelness(rvals)
    label_first = (l_card, l_len) <= (r_card, r_len)
    if l_card == r_card and abs(l_len - r_len) < 1e-9:
        warnings.append("Could not tell which tab-separated field is the label; assumed 'label<TAB>text'.")
    details["order"] = "label_text" if label_first else "text_label"
    texts, labels = [], []
    for row in rows:
        if "\t" not in row:
            texts.append(row.strip())
            labels.append(np.nan)
            continue
        if label_first:
            lab, txt = row.split("\t", 1)
        else:
            txt, lab = row.rsplit("\t", 1)
        texts.append(txt.strip())
        labels.append(lab.strip() or np.nan)
    no_tab = sum(1 for row in rows if "\t" not in row)
    if no_tab:
        warnings.append(f"{no_tab} line(s) have no tab, so they have no label.")
    return pd.DataFrame({"text": texts, "label": labels})


def _parse_text_lines(text: str, warnings: List[str], details: Dict[str, Any]) -> Tuple[pd.DataFrame, str]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise InputError("The file is empty.")
    probe = lines[:300]
    if sum(ln.lstrip().startswith("__label__") for ln in probe) >= 0.5 * len(probe):
        return _parse_fasttext(lines, warnings), "fasttext"
    if sum("\t" in ln for ln in probe) >= 0.8 * len(probe):
        return _parse_tab_pairs(lines, warnings, details), "tab_text"
    warnings.append("No labels found in this text file (one text per line). Only a hygiene scan is possible.")
    return pd.DataFrame({"text": [ln.strip() for ln in lines]}), "text_lines"


def _folder_records(entries: Iterable[Tuple[PurePosixPath, bytes]], warnings: List[str], details: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    encodings: set[str] = set()
    at_root = 0
    for rel, raw in entries:
        parts = rel.parts
        if len(parts) < 2:
            at_root += 1
            continue
        text, enc = decode_bytes(raw)
        encodings.add(enc)
        record = {"file": str(rel), "text": text.strip(), "label": parts[-2]}
        if len(parts) >= 3 and parts[-3].lower() in SPLIT_VALUES:
            record["split"] = parts[-3].lower()
        rows.append(record)
    if not rows:
        raise InputError("No <label>/<file>.txt entries found. Put each class's .txt files in a folder named after the class.")
    if at_root:
        warnings.append(f"{at_root} .txt file(s) are not inside a class folder and were ignored.")
    if len(encodings) > 1:
        warnings.append(f"The text files use mixed encodings ({', '.join(sorted(encodings))}).")
    details["encodings"] = sorted(encodings)
    df = pd.DataFrame(rows)
    if "split" in df.columns:
        df["split"] = df["split"].fillna("train")
        details["split_from_folders"] = True
    return df


def _strip_common_root(paths: List[PurePosixPath]) -> Tuple[List[PurePosixPath], Optional[str]]:
    """Drop one shared top folder (e.g. 'dataset/'), unless it is itself a split or class folder level."""
    if paths and all(len(p.parts) >= 3 for p in paths) and len({p.parts[0] for p in paths}) == 1:
        root = paths[0].parts[0]
        if root.lower() not in SPLIT_VALUES:
            return [PurePosixPath(*p.parts[1:]) for p in paths], root
    return paths, None


def _read_folder(path: Path, warnings: List[str], details: Dict[str, Any]) -> pd.DataFrame:
    files = sorted(p for p in path.rglob("*.txt") if p.is_file() and not any(part.startswith(".") for part in p.relative_to(path).parts))
    rels = [PurePosixPath(p.relative_to(path).as_posix()) for p in files]
    rels_stripped, root = _strip_common_root(rels)
    details["root"] = root
    return _folder_records(((r, f.read_bytes()) for r, f in zip(rels_stripped, files)), warnings, details)


def _read_zip(raw: bytes, warnings: List[str], details: Dict[str, Any]) -> Tuple[pd.DataFrame, str, Optional[str]]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise InputError("The zip file is damaged or not a zip archive.") from exc
    members = [
        m for m in archive.infolist()
        if not m.is_dir() and not m.filename.startswith("__MACOSX/") and not PurePosixPath(m.filename).name.startswith(".")
    ]
    txt = [m for m in members if m.filename.lower().endswith(".txt")]
    tabular = [m for m in members if PurePosixPath(m.filename).suffix.lower() in TABULAR_EXTENSIONS]
    if txt and any(len(PurePosixPath(m.filename).parts) >= 2 for m in txt):
        txt.sort(key=lambda m: m.filename)
        rels, root = _strip_common_root([PurePosixPath(m.filename) for m in txt])
        details["root"] = root
        df = _folder_records(((r, archive.read(m)) for r, m in zip(rels, txt)), warnings, details)
        return df, "folder_zip", None
    if len(tabular) == 1:
        member = tabular[0]
        details["member"] = member.filename
        df, fmt, enc = _parse_bytes(archive.read(member), PurePosixPath(member.filename).suffix.lower(), warnings, details)
        return df, f"zip:{fmt}", enc
    raise InputError(
        "The zip must contain class folders of .txt files (<label>/*.txt) or exactly one data file (CSV, TSV, JSONL, JSON, Excel)."
    )


def _parse_bytes(raw: bytes, suffix: str, warnings: List[str], details: Dict[str, Any]) -> Tuple[pd.DataFrame, str, Optional[str]]:
    if not raw.strip():
        raise InputError("The file is empty.")
    if suffix in {".xlsx", ".xlsm"}:
        return _read_excel(raw, warnings, details), "excel", None
    if suffix in {".parquet", ".pq"}:
        try:
            return pd.read_parquet(io.BytesIO(raw)), "parquet", None
        except Exception as exc:  # pyarrow raises several unrelated types
            raise InputError("Could not read the Parquet file; it may be damaged.") from exc
    if suffix == ".xls":
        raise InputError("Old .xls workbooks are not supported. Save the sheet as .xlsx or CSV and try again.")
    if suffix == ".zip":
        return _read_zip(raw, warnings, details)
    if _looks_binary(raw):
        raise InputError("This looks like a binary file, not text. Supported: CSV, TSV, JSONL/JSON, Excel (.xlsx), Parquet, .txt, or a zip of class folders.")

    text, encoding = decode_bytes(raw)
    warnings.extend(_encoding_warning(encoding))
    if suffix in {".jsonl", ".ndjson"}:
        df = _read_jsonl(text)
        fmt = "jsonl"
    elif suffix == ".json":
        df = _read_json(text)
        fmt = "json"
    elif suffix in TEXT_EXTENSIONS:
        df, fmt = _parse_text_lines(text, warnings, details)
    elif suffix in {".tsv", ".tab"}:
        details["delimiter"] = "\t"
        df, fmt = _read_delimited(text, "\t", warnings, details), "tsv"
    elif suffix == ".csv":
        delim = sniff_delimiter(text, preferred=",")
        details["delimiter"] = delim
        df = _read_delimited(text, delim, warnings, details)
        fmt = "csv" if delim != "\t" else "tsv"
    else:
        stripped = text.lstrip()
        if stripped.startswith(("[", "{")):
            df, fmt = _read_json(text), "json"
        elif stripped.startswith("__label__"):
            df, fmt = _parse_text_lines(text, warnings, details)
        else:
            delim = sniff_delimiter(text, preferred=",")
            details["delimiter"] = delim
            df, fmt = _read_delimited(text, delim, warnings, details), "csv"
    bad = df.attrs.pop("dd_bad_lines", None)
    if bad:
        warnings.append(f"{len(bad)} line(s) were not valid JSON objects and were skipped (first: line {bad[0]}).")
    return df, fmt, encoding


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(f.relative_to(path).as_posix().encode("utf-8") + b"\0")
            digest.update(f.read_bytes())
        return digest.hexdigest()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_columns(df: pd.DataFrame, warnings: List[str]) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() if str(c).strip() else f"column_{i + 1}" for i, c in enumerate(df.columns)]
    unnamed = [c for c in df.columns if c.startswith("Unnamed:")]
    empty_unnamed = [c for c in unnamed if df[c].isna().all()]
    if empty_unnamed:
        df = df.drop(columns=empty_unnamed)
    if df.columns.duplicated().any():
        seen: Dict[str, int] = {}
        cols = []
        for c in df.columns:
            seen[c] = seen.get(c, 0) + 1
            cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
        df.columns = cols
        warnings.append("Some column names were repeated; later copies were renamed with a _2, _3 suffix.")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def inspect_file(path: str | Path, *, header: Optional[bool] = None) -> FileInspection:
    """Detect the format and encoding, parse the file and suggest a column mapping.

    ``header`` overrides header-row detection for CSV/TSV files (None = detect).
    """
    path = Path(path)
    if not path.exists():
        raise InputError(f"File not found: {path}")
    warnings: List[str] = []
    details: Dict[str, Any] = {} if header is None else {"header_override": bool(header)}
    if path.is_dir():
        df = _read_folder(path, warnings, details)
        fmt, encoding = "folder", (details.get("encodings") or [None])[0]
    else:
        raw = path.read_bytes()
        df, fmt, encoding = _parse_bytes(raw, path.suffix.lower(), warnings, details)
        if fmt == "folder_zip":
            encoding = (details.get("encodings") or [None])[0]
    details.pop("header_override", None)
    df = _clean_columns(df, warnings)
    if df.empty or len(df.columns) == 0:
        raise InputError("No rows could be read from the file.")
    inspection = FileInspection(
        path=path,
        dataframe=df,
        format=fmt,
        encoding=encoding,
        sha256=_sha256_path(path),
        warnings=warnings,
        details=details,
    )
    inspection.suggestion = suggest_columns(df)
    return inspection


def _string_values(series: pd.Series) -> pd.Series:
    values = series.dropna()
    return values[values.map(lambda v: isinstance(v, str))]


def _split_like(series: pd.Series) -> bool:
    values = series.dropna().astype(str).str.strip().str.lower()
    values = values[values != ""]
    return bool(len(values)) and set(values.unique()) <= set(SPLIT_VALUES)


def _hint_rank(name: str, hints: Sequence[str]) -> int:
    lowered = name.lower().strip()
    if lowered in hints:
        return 0
    if any(h in re.split(r"[^a-z0-9]+", lowered) for h in hints if len(h) > 1):
        return 1
    return 2


def _is_long_text(series: pd.Series, n: int) -> bool:
    strings = _string_values(series)
    if len(strings) < 0.9 * max(1, series.notna().sum()) or strings.empty:
        return False
    return float(strings.str.len().mean()) >= 20 and strings.nunique() >= 0.8 * n


def _adjacent_text_pair(df: pd.DataFrame, columns: List[str], text_col: str) -> Optional[List[str]]:
    """The text column plus an adjacent long, mostly-unique text column, in file order."""
    n = len(df)
    if n < 2 or not _is_long_text(df[text_col], n):
        return None
    i = columns.index(text_col)
    for j in (i - 1, i + 1):
        if 0 <= j < len(columns) and _is_long_text(df[columns[j]], n):
            return [columns[min(i, j)], columns[max(i, j)]]
    return None


def join_text_columns(df: pd.DataFrame, columns: Sequence[str], sep: str = " ") -> Tuple[pd.DataFrame, str]:
    """Add one text column joining ``columns`` (missing parts skipped). Returns (frame, new column name)."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise InputError(f"Cannot join text columns {missing}: not in the file. Available columns: {list(map(str, df.columns))}")
    if len(columns) < 2:
        raise InputError("Joining text needs at least two columns.")
    name = " + ".join(columns)
    parts = df[list(columns)].astype(object).where(df[list(columns)].notna(), "")
    joined = parts.astype(str).apply(lambda row: sep.join(p.strip() for p in row if p.strip()), axis=1)
    out = df.copy()
    out[name] = joined
    return out, name


_URL_RE = re.compile(r"^(https?://|www\.)", re.I)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?")
_SLASH_DATE_RE = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")
_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp")
_ID_TOKENS = {"id", "uid", "guid", "uuid", "idx", "index", "key"}
_DATE_TOKENS = {"date", "time", "timestamp", "datetime", "created", "updated", "modified", "dob"}
FEATURE_MAX_CARDINALITY = 50  # categorical columns with more distinct values are not used as features


def _name_tokens(name: str) -> set:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))
    return {t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t}


def _is_continuous(series: pd.Series, max_card: int) -> bool:
    """A numeric column that is not a small set of classes (floats with many values, or counts/amounts)."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    values = series.dropna()
    if values.empty:
        return False
    nunique = int(values.nunique())
    integral = bool(np.all(np.isclose(values.to_numpy(dtype=float), np.round(values.to_numpy(dtype=float)))))
    if not integral:
        return nunique > 10
    return nunique > max_card and nunique > 0.5 * len(values)


def column_kind(series: pd.Series, name: str, n: int, max_card: int) -> str:
    """Classify a column: empty, constant, url, image_path, date, id, text, numeric or categorical."""
    values = series.dropna()
    if values.empty:
        return "empty"
    nunique = int(values.astype(str).nunique())
    if nunique <= 1:
        return "constant"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    strings = _string_values(series)
    mostly_str = len(strings) >= 0.9 * len(values)
    tokens = _name_tokens(name)
    if mostly_str:
        sample = strings.head(2000).str.strip()

        def share(fn: Any) -> float:
            return float(sample.map(fn).mean())

        if share(lambda v: bool(_URL_RE.match(v))) >= 0.8:
            return "url"
        if share(lambda v: v.lower().endswith(_IMAGE_EXT)) >= 0.8:
            return "image_path"
        if share(lambda v: bool(_ISO_DATE_RE.match(v) or _SLASH_DATE_RE.match(v))) >= 0.8:
            return "date"
    if tokens & _DATE_TOKENS and mostly_str and nunique > 1:
        return "date"
    if tokens & _ID_TOKENS and nunique >= 0.9 * n and n >= 2:
        return "id"
    if mostly_str:
        mean_len = float(strings.str.len().mean())
        mean_words = float(strings.str.split().str.len().mean())
        spread = nunique > max_card and (nunique > 20 or nunique >= 0.5 * n)
        if (mean_len >= 25 or mean_words >= 4) and spread:
            return "text"
        if mean_words >= 2.5 and spread and nunique >= 0.9 * n:
            return "text"  # short phrases, nearly all different: free text, not categories
    if n >= 2 and nunique == n and not series.isna().any():
        if pd.api.types.is_integer_dtype(series):
            span = float(values.max() - values.min()) + 1
            if span <= 1.5 * n:  # near-consecutive integers: a row counter, not a measurement
                return "id"
        elif mostly_str and float(strings.str.len().mean()) <= 40:
            return "id"
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return "numeric" if _is_continuous(series, max_card) else "categorical"
    return "categorical"


def suggest_columns(df: pd.DataFrame) -> ColumnSuggestion:
    """Suggest text, label, split, id and feature columns (the user can always override)."""
    n = len(df)
    s = ColumnSuggestion()
    columns = [str(c) for c in df.columns]
    max_card = max(MIN_CLASSES, min(100, n // 5))

    split_cands = [c for c in columns if _split_like(df[c])]
    if split_cands:
        s.split_col = sorted(split_cands, key=lambda c: (_hint_rank(c, ("split", "subset", "fold", "partition")), columns.index(c)))[0]
        s.reasons["split_col"] = "values are only train/test/val/dev"

    kinds = {c: column_kind(df[c], c, n, max_card) for c in columns}
    if s.split_col:
        kinds[s.split_col] = "split"
    s.kinds = kinds
    s.image_cols = [c for c in columns if kinds[c] == "image_path"]

    text_cands = [c for c in columns if kinds[c] == "text"]
    if text_cands:
        s.text_col = max(text_cands, key=lambda c: (float(_string_values(df[c]).str.len().mean()), -_hint_rank(c, TEXT_NAME_HINTS)))
        s.reasons["text_col"] = "string column with the longest average length"
        pair = _adjacent_text_pair(df, columns, s.text_col)
        s.text_join = pair if pair and all(kinds.get(c) == "text" for c in pair) else None
        if s.text_join:
            s.reasons["text_join"] = (
                f"'{s.text_join[0]}' and '{s.text_join[1]}' are adjacent long text columns "
                "(like title + description); you can choose to join them as the text"
            )

    label_cands = []
    for c in columns:
        if kinds[c] != "categorical":
            continue
        n_unique = int(df[c].dropna().nunique())
        if MIN_CLASSES <= n_unique <= max_card:
            col = df[c]
            type_rank = 0 if col.map(lambda v: isinstance(v, str)).mean() > 0.5 else (2 if pd.api.types.is_float_dtype(col) else 1)
            label_cands.append((_hint_rank(c, LABEL_NAME_HINTS), type_rank, -n_unique, -columns.index(c), c))
    if label_cands:
        s.label_col = min(label_cands)[4]
        s.reasons["label_col"] = f"{int(df[s.label_col].dropna().nunique())} distinct values (between 2 and {max_card})"
    else:
        # A label-named column with one value is still the label: validation then explains "only one class".
        single = [c for c in columns if kinds[c] == "constant" and _hint_rank(c, LABEL_NAME_HINTS) < 2]
        if single:
            s.label_col = single[0]
            s.reasons["label_col"] = "the only candidate, but it has a single value"
        target_names = LABEL_NAME_HINTS + ("price", "score", "value", "amount", "salary", "rating", "cost", "income", "revenue")
        numeric = [c for c in columns if kinds[c] == "numeric" and _hint_rank(c, target_names) < 2]
        if numeric and not single:
            s.continuous_target = numeric[0]

    id_cands = [c for c in columns if kinds[c] == "id" and c not in (s.text_col, s.label_col, s.split_col)
                and not df[c].isna().any() and df[c].nunique() == n]  # suggested only when every value is unique
    if id_cands:
        s.id_col = min(id_cands, key=lambda c: (_hint_rank(c, ID_NAME_HINTS), columns.index(c)))
        s.reasons["id_col"] = "every value is unique"

    roles = {c for c in (s.text_col, s.label_col, s.split_col, s.id_col) if c}
    skip_reason = {
        "constant": "the same value in every row", "empty": "no values", "url": "web addresses (not a feature)",
        "image_path": "image file paths (images are not audited)", "date": "dates are not used as features",
        "id": "looks like an ID (a unique value per row)", "text": "free text (use it as the text, or join it)",
    }
    for c in columns:
        if c in roles:
            continue
        kind = kinds[c]
        if kind in skip_reason:
            s.excluded_columns[c] = skip_reason[kind]
        elif kind == "categorical" and int(df[c].dropna().nunique()) > FEATURE_MAX_CARDINALITY:
            s.excluded_columns[c] = f"more than {FEATURE_MAX_CARDINALITY} distinct values (too many categories)"
        else:
            s.feature_cols.append(c)
    if s.text_col:
        s.mode = "text"
    elif s.feature_cols and s.label_col:
        s.mode = "tabular"
        s.reasons["mode"] = "no text column: the labelled columns are used as tabular features"
    else:
        s.mode = "none"
    return s


def count_long_texts(texts: Sequence[str], max_tokens: int = MAX_TOKENS, backbone_id: str = "minilm_l6") -> Tuple[int, str]:
    """Count texts longer than ``max_tokens`` tokens (truncated by the extractor).

    Uses the backbone tokenizer when it is available offline; otherwise an
    estimate (word-piece count approximated from words and punctuation).
    """
    texts = [str(t) for t in texts]
    try:
        from transformers import AutoTokenizer

        from datadoctor.extractors.text import TEXT_BACKBONES

        tokenizer = AutoTokenizer.from_pretrained(TEXT_BACKBONES[backbone_id]["model_name"], local_files_only=True)
        lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]]
        return int(sum(length > max_tokens for length in lengths)), f"tokenizer:{backbone_id}"
    except Exception:  # tokenizer not cached / transformers unavailable: fall back to an estimate
        pieces = re.compile(r"\w+|[^\w\s]")
        estimate = [int(len(pieces.findall(t)) * 1.15) + 2 for t in texts]
        return int(sum(length > max_tokens for length in estimate)), "estimate"


_ENGLISH_STOPWORDS = frozenset(
    """the of and to a in is was for on that with as by at from it be are this an has have had were or not but
    its his her their they he she we you i will would said after over new more about than who which into up out
    after also two one first last year years"""
    .split()
)
_LETTERS = re.compile(r"[^\W\d_]+")
LANGUAGE_SAMPLE = 500


def language_check(texts: Sequence[str], sample: int = LANGUAGE_SAMPLE, seed: int = 0) -> Dict[str, Any]:
    """Cheap check of whether most texts look English (DD11).

    A text looks English when at least 80% of its letters are a-z and English
    stopwords make up at least 8% of its words; texts with fewer than 4 words
    are not counted. This only decides whether to *suggest* the multilingual
    profile; it is not a language identifier.
    """
    texts = [str(t) for t in texts]
    if len(texts) > sample:
        idx = np.random.default_rng(seed).choice(len(texts), size=sample, replace=False)
        texts = [texts[i] for i in sorted(idx)]
    english = non_english = 0
    for text in texts:
        words = _LETTERS.findall(text.lower())
        if len(words) < 4:
            continue
        letters = "".join(words)
        ascii_frac = sum("a" <= ch <= "z" for ch in letters) / max(1, len(letters))
        stop_frac = sum(w in _ENGLISH_STOPWORDS for w in words) / len(words)
        if ascii_frac >= 0.8 and stop_frac >= 0.08:
            english += 1
        else:
            non_english += 1
    checked = english + non_english
    fraction = non_english / checked if checked else 0.0
    return {
        "method": "stopword heuristic",
        "texts_checked": checked,
        "non_english_fraction": round(fraction, 4),
        "suggest_multilingual": bool(checked >= 10 and fraction > 0.5),
    }


def _example(df: pd.DataFrame, idx: Any, text_col: Optional[str]) -> Dict[str, Any]:
    text = df.at[idx, text_col] if text_col and text_col in df.columns else None
    preview = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)[:80]
    return {"row": int(df.at[idx, SOURCE_ROW_COL]) + 1, "text": preview}


def _normalise_label(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        return value if value else np.nan
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return int(value)
    return value


def _merge_label_variants(labels: pd.Series) -> Tuple[pd.Series, List[Dict[str, Any]]]:
    """Group string labels that differ only by case or spacing ("Positive", "positive ").

    The canonical spelling is the most frequent variant. Returns (merged labels, variant list); the list
    has one entry per group with more than one spelling, so the user can see (and undo) the merge.
    """
    spaced = labels.map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)
    keys = spaced.map(lambda v: v.casefold() if isinstance(v, str) else v)
    out = spaced.copy()
    variants: List[Dict[str, Any]] = []
    for key in keys[keys.map(lambda v: isinstance(v, str))].unique():
        mask = keys == key
        counts = labels[mask].value_counts()
        raw_counts = spaced[mask].value_counts()
        if len(counts) < 2:
            continue
        canonical = sorted(raw_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        out[mask] = canonical
        variants.append({
            "canonical": canonical,
            "variants": [{"value": str(v), "count": int(c)} for v, c in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))],
        })
    variants.sort(key=lambda d: d["canonical"])
    return out, variants


def _continuous_label(values: pd.Series) -> bool:
    """True when the chosen label column is a measurement, not a set of classes."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().mean() > 0.05:
        return False
    return _is_continuous(numeric, max(MIN_CLASSES, min(100, len(values) // 5)))


def prepare_labelled_frame(
    df: pd.DataFrame,
    text_col: str,
    label_col: Optional[str],
    *,
    split_col: Optional[str] = None,
    id_col: Optional[str] = None,
    true_label_col: Optional[str] = None,
    encoding: Optional[str] = None,
    count_tokens: bool = True,
    backbone_id: str = "minilm_l6",
    join_text_cols: Optional[Sequence[str]] = None,
    merge_label_variants: bool = True,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Clean a parsed frame under a column mapping and report what changed.

    Returns a frame with ``__dd_source_row__`` and ``__dd_split__`` (train/test)
    added; rows with empty text or (when labelled) a missing label are removed.
    Never raises for data problems: they go in the report, and
    ``report.can_audit_labels`` says whether a label audit is possible.
    With ``join_text_cols`` the text is those columns joined with a space, in a
    new column named ``"a + b"`` (``text_col`` is then ignored).
    """
    text_columns = [text_col]
    if join_text_cols:
        df, text_col = join_text_columns(df, join_text_cols)
        text_columns = list(join_text_cols)
    for col, role in ((text_col, "text"), (label_col, "label"), (split_col, "split"), (id_col, "id"), (true_label_col, "clean label")):
        if col is not None and col not in df.columns:
            raise InputError(f"The {role} column {col!r} is not in the file. Available columns: {list(map(str, df.columns))}")
    if label_col is not None and label_col == text_col:
        raise InputError("The text column and the label column must be different.")

    work = df.copy()
    work[SOURCE_ROW_COL] = np.arange(len(work), dtype=np.int64)
    report = ValidationReport(
        rows_read=int(len(work)), rows_kept=0, encoding=encoding, has_labels=label_col is not None, text_columns=text_columns
    )
    warnings = report.warnings

    texts = work[text_col]
    empty_text = texts.isna() | texts.astype(str).str.strip().eq("")
    report.dropped_empty_text = int(empty_text.sum())
    report.dropped_empty_text_examples = [_example(work, i, None) for i in work.index[empty_text][:EXAMPLES_PER_PROBLEM]]
    work = work.loc[~empty_text].copy()
    work[text_col] = work[text_col].astype(str)

    if label_col is not None:
        missing = work[label_col].map(_normalise_label).isna()
        report.dropped_missing_label = int(missing.sum())
        report.dropped_missing_label_examples = [_example(work, i, text_col) for i in work.index[missing][:EXAMPLES_PER_PROBLEM]]
        work = work.loc[~missing].copy()
        # Normalise only after dropping NaN, or pandas keeps integral labels as floats (1.0).
        work[label_col] = pd.Series([_normalise_label(v) for v in work[label_col]], index=work.index, dtype=object)
        kinds = {type(v) for v in work[label_col]}
        if len(kinds) > 1:
            work[label_col] = work[label_col].astype(str)
            warnings.append("The label column mixes numbers and text; all labels are treated as text.")
        if label_col is not None and len(work):
            merged, variants = _merge_label_variants(work[label_col])
            report.label_variants = variants
            if variants and merge_label_variants:
                report.labels_merged_rows = int((merged != work[label_col]).sum())
                work[label_col] = merged
                report.label_variants_merged = True
                warnings.append(
                    f"Merged label spellings that differ only by case or spacing in {len(variants)} class(es) "
                    f"({report.labels_merged_rows} rows changed). You can undo this on Data Intake."
                )
            elif variants:
                warnings.append(
                    f"{len(variants)} class(es) have spellings that differ only by case or spacing and are kept apart "
                    "(merging is switched off)."
                )

    if true_label_col is not None:
        work[true_label_col] = work[true_label_col].map(_normalise_label)
        no_truth = work[true_label_col].isna()
        if no_truth.any():
            warnings.append(f"{int(no_truth.sum())} row(s) without a clean label were removed (benchmark mode).")
            work = work.loc[~no_truth].copy()

    if split_col is not None:
        raw_split = work[split_col]
        lowered = raw_split.astype(str).str.strip().str.lower()
        blank = raw_split.isna() | lowered.eq("") | lowered.eq("nan")
        unknown = sorted(set(lowered[~blank]) - set(SPLIT_VALUES))
        if unknown:
            report.blocking_reason = (
                f"The split column {split_col!r} has values other than train/test/val/dev: {unknown[:5]}. "
                "Choose another split column or none."
            )
        mapped = lowered.map(SPLIT_VALUES).where(~blank, "train").fillna("train")
        held_out = lowered.isin(HELD_OUT_ALIASES)
        if held_out.any():
            warnings.append(f"{int(held_out.sum())} row(s) marked val/dev are treated as test (held out, not audited).")
        if blank.any():
            warnings.append(f"{int(blank.sum())} row(s) have no split value and are treated as train.")
        work[SPLIT_COL] = mapped.astype(str)
    else:
        work[SPLIT_COL] = "train"
    report.split_counts = {k: int(v) for k, v in work[SPLIT_COL].value_counts().items()}

    if id_col is not None:
        dup = work[id_col].duplicated(keep=False) & work[id_col].notna()
        report.duplicate_ids = int(work.loc[dup, id_col].nunique())
        report.duplicate_id_examples = [str(v) for v in work.loc[dup, id_col].drop_duplicates().head(EXAMPLES_PER_PROBLEM)]
        if report.duplicate_ids:
            warnings.append(f"{report.duplicate_ids} id value(s) appear more than once; ids are kept for traceability only.")

    report.rows_kept = int(len(work))
    if len(work):
        report.language = language_check(work[text_col].tolist())
        if report.language["suggest_multilingual"] and not backbone_id.startswith("multilingual"):
            warnings.append(
                f"About {report.language['non_english_fraction']:.0%} of the checked texts do not look English. "
                "The default backbones are English; consider the multilingual profile (--multilingual)."
            )
    if count_tokens and len(work):
        report.long_texts, report.token_count_method = count_long_texts(work[text_col].tolist(), MAX_TOKENS, backbone_id)
        if report.long_texts:
            warnings.append(f"{report.long_texts} text(s) are longer than {MAX_TOKENS} tokens and will be truncated for embedding.")

    if label_col is None:
        report.can_audit_labels = False
        if report.blocking_reason is None:
            report.blocking_code = "no_label"
            report.blocking_reason = (
                "No label column was chosen, so labels cannot be audited. You can still scan for duplicates and "
                "near-duplicates, or run a data-quality scan of the other columns."
            )
        return work.reset_index(drop=True), report

    if report.blocking_reason is not None:
        report.blocking_code = report.blocking_code or "bad_split"
    train = work[SPLIT_COL] == "train"
    counts = work.loc[train, label_col].astype(str).value_counts()
    report.class_counts = {str(k): int(v) for k, v in counts.items()}
    report.n_classes = int(len(counts))
    report.rare_classes = {k: v for k, v in report.class_counts.items() if v < MIN_CLASS_SIZE}
    n_labelled_train = int(train.sum())
    if report.blocking_reason is None and n_labelled_train and _continuous_label(work.loc[train, label_col]):
        report.blocking_code = "continuous_target"
        report.class_counts, report.n_classes, report.rare_classes = {}, 0, {}
        report.blocking_reason = (
            f"The column {label_col!r} looks like a continuous number (a measurement or amount), not a set of classes. "
            "DataDoctor audits class labels, so it cannot check a regression target. "
            "Choose a column with a small set of categories as the label, or run a data-quality scan instead."
        )
    if report.rare_classes and report.blocking_reason is None:
        warnings.append(
            f"{len(report.rare_classes)} class(es) have fewer than {MIN_CLASS_SIZE} training rows and are excluded from scoring "
            f"(their rows are kept and marked, not deleted): {sorted(report.rare_classes)[:5]}"
        )
    if report.blocking_reason is None:
        usable = [v for v in report.class_counts.values() if v >= MIN_CLASS_SIZE]
        if report.n_classes < MIN_CLASSES:
            report.blocking_code = "single_class" if report.n_classes == 1 else "too_few_classes"
            only = f" ({next(iter(report.class_counts))!r})" if report.n_classes == 1 else ""
            report.blocking_reason = (
                f"Not enough data to audit labels: only {report.n_classes} class{only} after cleaning, so there is nothing to "
                f"compare labels against (at least {MIN_CLASSES} classes are needed). "
                "Check that you picked the right label column. You can still scan for duplicates."
            )
        elif n_labelled_train < MIN_LABELLED_ROWS:
            report.blocking_code = "too_few_rows"
            report.blocking_reason = (
                f"Not enough data to audit labels: {n_labelled_train} labelled training row(s) after cleaning "
                f"(at least {MIN_LABELLED_ROWS} are needed to audit reliably). Add more labelled rows, or scan for duplicates."
            )
        elif len(usable) < MIN_CLASSES:
            report.blocking_code = "too_few_classes"
            report.blocking_reason = (
                f"Not enough data to audit labels: fewer than {MIN_CLASSES} classes have at least {MIN_CLASS_SIZE} training rows, "
                "so labels cannot be compared. "
                "Merge or remove the tiny classes, or scan for duplicates."
            )
    if report.blocking_reason is None and usable:
        smallest = min(usable)
        folds = max(2, min(5, smallest))
        if folds < 5:
            warnings.append(
                f"The smallest scored class has {smallest} rows, so the out-of-fold probe will use {folds}-fold "
                "cross-validation instead of 5-fold; scores for that class are noisy."
            )
    report.can_audit_labels = report.blocking_reason is None
    return work.reset_index(drop=True), report


def validate_mapping(inspection: FileInspection, text_col: str, label_col: Optional[str], **kwargs: Any) -> ValidationReport:
    """Validation report for a mapping, without keeping the cleaned frame."""
    _, report = prepare_labelled_frame(inspection.dataframe, text_col, label_col, encoding=inspection.encoding, **kwargs)
    report.warnings = list(inspection.warnings) + report.warnings
    report.header_row = inspection.details.get("header")
    return report


__all__ = [
    "ColumnSuggestion",
    "FileInspection",
    "InputError",
    "MAX_TOKENS",
    "MIN_CLASSES",
    "MIN_CLASS_SIZE",
    "MIN_LABELLED_ROWS",
    "SOURCE_ROW_COL",
    "SPLIT_COL",
    "ValidationReport",
    "count_long_texts",
    "decode_bytes",
    "detect_header",
    "inspect_file",
    "join_text_columns",
    "language_check",
    "prepare_labelled_frame",
    "sniff_delimiter",
    "suggest_columns",
    "validate_mapping",
]
