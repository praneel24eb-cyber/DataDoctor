from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from datadoctor.review.store import ReviewStore


def export_decisions(scores_path: str | Path, store: ReviewStore, output_path: str | Path,
                     *, fingerprint: str, config: dict[str, Any] | None = None) -> tuple[Path, Path]:
    scores_path, output_path = Path(scores_path), Path(output_path)
    df = pd.read_parquet(scores_path) if scores_path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(scores_path)
    required = {"sample_id", "given_label"}
    if missing := required - set(df): raise ValueError(f"Scores file missing columns: {sorted(missing)}")
    history = store.decisions(fingerprint)
    latest = {d["sample_id"]: d for d in store.decisions(fingerprint, latest_only=True)}
    rows = []
    for _, sample in df.iterrows():
        d = latest.get(int(sample.sample_id))
        if not d: continue
        record = {"sample_id": int(sample.sample_id), "original_label": int(sample.given_label),
          "final_label": d["final_label"], "changed": d["final_label"] is not None and int(d["final_label"]) != int(sample.given_label),
          "decision": d["decision"], "decision_id": d["decision_id"], "suggestion_source": d["suggestion_source"]}
        for context_col in ("reference", "text", "ref", "sample_sha1"):
            if context_col in sample.index: record[context_col] = sample[context_col]
        rows.append(record)
    corrected = pd.DataFrame(rows)
    ordered = [c for c in ("sample_id", "text", "reference", "ref", "sample_sha1", "original_label", "final_label", "changed", "decision", "decision_id", "suggestion_source") if c in corrected]
    corrected = corrected[ordered]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() in {".parquet", ".pq"}: corrected.to_parquet(output_path, index=False)
    else: corrected.to_csv(output_path, index=False)
    audit_path = output_path.with_name("audit_log.json")
    audit_path.write_text(json.dumps({"dataset_fingerprint": fingerprint, "scores_sha256": hashlib.sha256(scores_path.read_bytes()).hexdigest(),
      "datadoctor_version": "2.1.0", "config": config or {}, "decisions": history}, indent=2, default=str), encoding="utf-8")
    return output_path, audit_path
