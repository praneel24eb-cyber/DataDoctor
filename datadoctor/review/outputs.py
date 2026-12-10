"""Corrected-dataset export for a run directory (P4).

The original input is never modified: every output is a new file under
``runs/<run_id>/exports/``. Each changed label is traceable either to a
reviewer decision (``decision_id``) or to the auto-apply policy named in
``audit_log.json``.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

POLICIES = ("reviewed_only", "reviewed_plus_llm_accepted", "reviewed_plus_auto_flag")
DEFAULT_POLICY = "reviewed_only"
LABEL_SOURCES = ("original", "human", "llm_accepted", "auto_flag_suggested")

# Decisions that set the label. "skip" defers the sample, so a policy may still apply.
HUMAN_DECISIONS = ("confirm_original", "accept_suggestion", "custom_label", "dismiss")

CORRECTED_COLUMNS = [
    "sample_id",
    "text",
    "split",
    "original_label",
    "final_label",
    "label_source",
    "changed",
    "route_bucket",
    "fused_score",
    "decision_id",
    "original_label_id",
    "final_label_id",
]
EXTRA_COLUMNS = ["source_row", "source_id", "suggested_label", "suggestion_source", "suggestion_confidence", "llm_source"]
DELIMITER_NAMES = {";": "semicolon", "\t": "tab", "|": "pipe"}
_EXCEL_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class ExportError(ValueError):
    """A user-facing problem with an export request."""


@dataclass
class ExportResult:
    files: Dict[str, Path]
    summary: Dict[str, Any]
    corrected: pd.DataFrame
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)


def _latest_decisions(decisions: Sequence[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    latest: Dict[int, Dict[str, Any]] = {}
    for d in sorted(decisions, key=lambda d: int(d["decision_id"])):
        latest[int(d["sample_id"])] = d
    return latest


def corrected_frame(scores: pd.DataFrame, class_names: Sequence[str], decisions: Sequence[Dict[str, Any]],
                    policy: str = DEFAULT_POLICY) -> pd.DataFrame:
    """All rows of the run with their final label under ``policy``.

    Precedence: a reviewer decision always wins; then the policy's auto-applied suggestion; otherwise
    the original label. Only the LATEST decision per sample counts: if it is a "skip" the row is
    undecided again, so an earlier accept/confirm no longer applies.
    """
    if policy not in POLICIES:
        raise ExportError(f"Unknown export policy {policy!r}; choose one of {list(POLICIES)}.")
    names = list(class_names)
    n = len(scores)
    original = scores["given_label"].to_numpy(dtype=np.int64)
    final = original.copy()
    source = np.full(n, "original", dtype=object)
    decision_id = np.full(n, np.nan)

    bucket = scores["route_bucket"].astype(str).to_numpy()
    if policy == "reviewed_plus_llm_accepted":
        llm = scores["llm_suggested_label"]
        mask = (
            (bucket == "llm_judge")
            & scores["llm_source"].isin(["live", "mock"]).to_numpy()
            & llm.notna().to_numpy()
        )
        llm_values = llm.fillna(-1).to_numpy(dtype=np.int64)
        mask &= llm_values != original
        final[mask] = llm_values[mask]
        source[mask] = "llm_accepted"
    elif policy == "reviewed_plus_auto_flag":
        sug = scores["suggested_label"]
        sug_values = sug.fillna(-1).to_numpy(dtype=np.int64)
        mask = (bucket == "auto_flag") & sug.notna().to_numpy() & (sug_values != original)
        final[mask] = sug_values[mask]
        source[mask] = "auto_flag_suggested"

    position = {int(sid): k for k, sid in enumerate(scores["sample_id"].to_numpy())}
    for sid, d in _latest_decisions(decisions).items():  # latest first, then drop skips (not the other way round)
        k = position.get(sid)
        if k is None or d["decision"] not in HUMAN_DECISIONS:
            continue
        label = d.get("final_label")
        final[k] = original[k] if label is None else int(label)  # dismiss keeps the original label
        source[k] = "human"
        decision_id[k] = int(d["decision_id"])

    out = pd.DataFrame({"sample_id": scores["sample_id"].to_numpy(dtype=np.int64)})
    out["text"] = scores["text"].astype(str).to_numpy()
    out["split"] = scores["split"].astype(str).to_numpy()
    out["original_label"] = [names[int(v)] for v in original]
    out["final_label"] = [names[int(v)] for v in final]
    out["label_source"] = source
    out["changed"] = final != original
    out["route_bucket"] = bucket
    out["fused_score"] = scores["fused_score"].to_numpy(dtype=np.float64)
    out["decision_id"] = pd.array(decision_id, dtype="Int64")
    out["original_label_id"] = original
    out["final_label_id"] = final
    for col in EXTRA_COLUMNS:
        if col == "suggested_label" and "suggested_label_name" in scores:
            out[col] = scores["suggested_label_name"].astype(str).to_numpy()
        elif col in scores:
            out[col] = scores[col].to_numpy()
    return out


def hygiene_drops(hygiene: pd.DataFrame, *, drop_exact_duplicates: bool, drop_test_leakage: bool) -> Dict[int, Dict[str, Any]]:
    """Rows removed by the hygiene drop flags: ``{sample_id: {"reason", "related_sample_id"}}``.

    Exact duplicates inside one split keep their first copy (lowest sample id).
    Train/test leakage drops the test-side copy, so the training data stays whole.
    """
    drops: Dict[int, Dict[str, Any]] = {}
    if hygiene is None or hygiene.empty or "issue" not in hygiene:
        return drops

    def _add(sid: int, reason: str, related: int) -> None:
        if sid in drops:
            drops[sid]["reason"] += f"; {reason}"
        else:
            drops[sid] = {"reason": reason, "related_sample_id": int(related)}

    if drop_exact_duplicates:
        dups = hygiene[(hygiene["issue"] == "exact_dup") & (hygiene["split_i"].astype(str) == hygiene["split_j"].astype(str))]
        for _, r in dups.sort_values(["sample_id_i", "sample_id_j"]).iterrows():
            keep, drop = sorted((int(r["sample_id_i"]), int(r["sample_id_j"])))
            if keep in drops:  # the kept copy is itself a later duplicate of another row
                continue
            if drop not in drops:
                _add(drop, f"exact duplicate of sample {keep} (kept)", keep)
    if drop_test_leakage:
        leaks = hygiene[hygiene["issue"] == "cross_split_leak"]
        for _, r in leaks.sort_values(["sample_id_i", "sample_id_j"]).iterrows():
            sides = {str(r["split_i"]): int(r["sample_id_i"]), str(r["split_j"]): int(r["sample_id_j"])}
            if "test" not in sides or "train" not in sides:
                continue
            kind = "exact copy" if str(r.get("detection")) == "sha1" else f"near-duplicate (similarity {float(r['similarity']):.3f})"
            _add(sides["test"], f"test-split leakage: {kind} of train sample {sides['train']}", sides["train"])
    return drops


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(lambda v: _EXCEL_ILLEGAL.sub(" ", v) if isinstance(v, str) else v)
    return out


def _single_line(text: str) -> str:
    return " ".join(str(text).split())


def write_input_format(df: pd.DataFrame, input_info: Dict[str, Any], exports: Path) -> Optional[Path]:
    """Write the corrected rows in the input's own format (DD6). Returns None when that is plain CSV
    (``corrected.csv`` already is the mirror)."""
    fmt = str(input_info.get("format") or "csv")
    details = input_info.get("details") or {}
    if fmt.startswith("zip:"):
        fmt = fmt.split(":", 1)[1]
    if fmt == "csv":
        delimiter = details.get("delimiter", ",")
        if delimiter == ",":
            return None
        path = exports / f"corrected_{DELIMITER_NAMES.get(delimiter, 'delimited')}.csv"
        df.to_csv(path, index=False, sep=delimiter, encoding="utf-8")
        return path
    if fmt == "tsv":
        path = exports / "corrected.tsv"
        df.to_csv(path, index=False, sep="\t", encoding="utf-8")
        return path
    if fmt == "jsonl":
        path = exports / "corrected.jsonl"
        df.to_json(path, orient="records", lines=True, force_ascii=False)
        return path
    if fmt == "json":
        path = exports / "corrected.json"
        df.to_json(path, orient="records", force_ascii=False, indent=1)
        return path
    if fmt == "excel":
        path = exports / "corrected.xlsx"
        _excel_safe(df).to_excel(path, index=False, sheet_name="corrected")
        return path
    if fmt == "parquet":
        path = exports / "corrected.parquet"
        df.to_parquet(path, index=False)
        return path
    if fmt == "fasttext":
        path = exports / "corrected.txt"
        lines = [f"__label__{_single_line(lbl).replace(' ', '_')} {_single_line(txt)}" for lbl, txt in zip(df["final_label"], df["text"])]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    if fmt == "tab_text":
        path = exports / "corrected.txt"
        label_first = details.get("order", "label_text") == "label_text"
        pairs = zip(df["final_label"], df["text"])
        lines = [
            f"{_single_line(lbl)}\t{_single_line(txt)}" if label_first else f"{_single_line(txt)}\t{_single_line(lbl)}"
            for lbl, txt in pairs
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    if fmt in ("folder", "folder_zip"):
        path = exports / "corrected.zip"
        with_split = bool(details.get("split_from_folders"))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for sid, split, label, text in zip(df["sample_id"], df["split"], df["final_label"], df["text"]):
                safe_label = re.sub(r"[\\/:*?\"<>|]", "_", str(label)) or "_"
                parts = ["corrected"] + ([str(split)] if with_split else []) + [safe_label, f"{int(sid)}.txt"]
                info = zipfile.ZipInfo("/".join(parts), date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, str(text).encode("utf-8"))
        path.write_bytes(buf.getvalue())
        return path
    return None


def export_corrected(
    *,
    run: Dict[str, Any],
    scores: pd.DataFrame,
    hygiene: pd.DataFrame,
    decisions: Sequence[Dict[str, Any]],
    exports: Path,
    policy: str = DEFAULT_POLICY,
    drop_exact_duplicates: bool = False,
    drop_test_leakage: bool = False,
    run_settings_keys: Sequence[str] = (),
) -> ExportResult:
    """Write corrected.csv, the input-format mirror, changes_only.csv, dropped_rows.csv and audit_log.json."""
    exports = Path(exports)
    exports.mkdir(parents=True, exist_ok=True)
    corrected = corrected_frame(scores, run["class_names"], decisions, policy)
    drops = hygiene_drops(hygiene, drop_exact_duplicates=drop_exact_duplicates, drop_test_leakage=drop_test_leakage)
    drop_mask = corrected["sample_id"].isin(list(drops)).to_numpy()
    dropped = corrected.loc[drop_mask].copy()
    dropped["drop_reason"] = [drops[int(s)]["reason"] for s in dropped["sample_id"]]
    dropped["related_sample_id"] = [drops[int(s)]["related_sample_id"] for s in dropped["sample_id"]]
    kept = corrected.loc[~drop_mask].reset_index(drop=True)
    columns = CORRECTED_COLUMNS + [c for c in EXTRA_COLUMNS if c in kept.columns]
    kept = kept[columns]

    files: Dict[str, Path] = {}
    files["corrected_csv"] = exports / "corrected.csv"
    kept.to_csv(files["corrected_csv"], index=False, encoding="utf-8")
    mirror = write_input_format(kept, run.get("input") or {}, exports)
    if mirror is not None:
        files["corrected_input_format"] = mirror
    files["changes_only"] = exports / "changes_only.csv"
    kept.loc[kept["changed"]].to_csv(files["changes_only"], index=False, encoding="utf-8")
    files["dropped_rows"] = exports / "dropped_rows.csv"
    dropped_cols = ["sample_id", "source_row", "text", "split", "original_label", "final_label", "drop_reason", "related_sample_id"]
    dropped[[c for c in dropped_cols if c in dropped.columns]].to_csv(files["dropped_rows"], index=False, encoding="utf-8")

    changed_by_source = kept.loc[kept["changed"], "label_source"].value_counts().to_dict()
    llm_sources = set(kept.loc[kept["label_source"] == "llm_accepted", "llm_source"].astype(str)) if "llm_source" in kept else set()
    summary = {
        "policy": policy,
        "drop_exact_duplicates": bool(drop_exact_duplicates),
        "drop_test_leakage": bool(drop_test_leakage),
        "rows_in_run": int(len(corrected)),
        "rows_exported": int(len(kept)),
        "rows_dropped": int(len(dropped)),
        "rows_changed": int(kept["changed"].sum()),
        "changed_by_source": {str(k): int(v) for k, v in changed_by_source.items()},
        "human_decisions_applied": int((kept["label_source"] == "human").sum()),
        "mock_llm_suggestions_applied": "mock" in llm_sources,
        "encoding": "utf-8",
    }
    warnings: List[str] = []
    if summary["mock_llm_suggestions_applied"]:
        warnings.append("Mock LLM (placeholder) suggestions were auto-applied: they are not real LLM judgements.")
    if policy != DEFAULT_POLICY:
        warnings.append(f"Auto-apply policy {policy!r} was chosen explicitly; label_source shows which rows it changed.")

    input_info = run.get("input") or {}
    audit_log = {
        "audit_log_version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "datadoctor_version": (run.get("versions") or {}).get("datadoctor"),
        "run_id": run.get("run_id"),
        "dataset_fingerprint": run.get("dataset_fingerprint"),
        "input": {
            "file_name": input_info.get("file_name"),
            "sha256": input_info.get("sha256"),
            "format": input_info.get("format"),
            "encoding": input_info.get("encoding"),
        },
        "policy": policy,
        "policy_rule": {
            "reviewed_only": "Only reviewer decisions change labels.",
            "reviewed_plus_llm_accepted": "Reviewer decisions, plus the LLM judge's suggestion on llm_judge rows where it differs from the given label.",
            "reviewed_plus_auto_flag": "Reviewer decisions, plus the suggested label on auto_flag rows.",
        }[policy],
        "human_decisions_override_policy": True,
        "drop_flags": {"drop_exact_duplicates": bool(drop_exact_duplicates), "drop_test_leakage": bool(drop_test_leakage)},
        "dropped_rows": [
            {"sample_id": int(s), **drops[int(s)]} for s in dropped["sample_id"]
        ],
        "summary": summary,
        "warnings": warnings,
        "decisions": list(decisions),
        "run": {k: run.get(k) for k in run_settings_keys if k in run},
    }
    files["audit_log"] = exports / "audit_log.json"
    # Output checksums let a later reader confirm the files match this log.
    audit_log["outputs"] = {name: {"file": p.name, "sha256": _sha256(p)} for name, p in files.items() if name != "audit_log"}
    files["audit_log"].write_text(json.dumps(audit_log, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    return ExportResult(files=files, summary=summary, corrected=kept, dropped=dropped)
