"""Data-quality scan for files with no usable label.

This is NOT label-error detection: it profiles the columns and flags rows that look wrong on their own
(duplicates, outliers, sign/range anomalies). It never changes the original file; it writes an annotated copy
(one flag column per check plus plain-language reasons) and a short HTML report.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from datadoctor.io import universal

ROBUST_Z = 3.5            # |value - median| / (1.4826 * MAD): the usual "modified z-score" cut-off
SIGN_MAJORITY = 0.95      # a column is "almost always one sign" at this share
RANGE_SHARE = 0.98        # a fraction column is "almost always within [0, 1]" at this share
MULTIVARIATE_MAX_ROWS = 50_000
MULTIVARIATE_Z = 6.0  # on the robust z of the isolation-forest score; 3.5 flagged ~3% of clean Gaussian data
NEAR_DUPLICATE_EPS = 0.005  # distance in standard deviations (per column, RMS) below which two rows are near-identical
MAX_FINDINGS = 1000
FLAG_COLUMNS = (
    "dq_duplicate", "dq_near_duplicate", "dq_outlier", "dq_multivariate_outlier", "dq_sign_anomaly", "dq_range_anomaly",
)
NOT_LABEL_DETECTION = (
    "This is a data-quality scan, not label-error detection. It looks at each column and row on its own "
    "(missing values, duplicates, outliers, sign and range anomalies); it does not check whether any label is correct."
)
_FRACTION_TOKENS = {"fraction", "ratio", "share", "proportion", "prob", "probability", "pct", "percent"}


@dataclass
class QualityResult:
    n_rows: int
    n_columns: int
    profile: List[Dict[str, Any]]
    findings: List[Dict[str, Any]]
    summary: Dict[str, Any]
    annotated: pd.DataFrame
    notes: List[str] = field(default_factory=list)

    def to_dict(self, max_findings: int = 200) -> Dict[str, Any]:
        return {
            "n_rows": self.n_rows, "n_columns": self.n_columns, "profile": self.profile,
            "findings": self.findings[:max_findings], "n_findings": len(self.findings), "summary": self.summary,
            "notes": self.notes, "disclaimer": NOT_LABEL_DETECTION,
        }


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def _profile(df: pd.DataFrame) -> List[Dict[str, Any]]:
    n = len(df)
    max_card = max(universal.MIN_CLASSES, min(100, n // 5))
    rows = []
    for c in df.columns:
        s = df[c]
        kind = universal.column_kind(s, str(c), n, max_card)
        missing = int(s.isna().sum())
        entry = {
            "column": str(c), "type": kind, "dtype": str(s.dtype), "missing": missing,
            "missing_pct": round(100.0 * missing / n, 2) if n else 0.0, "unique": int(s.dropna().nunique()),
            "flags": [], "analysed": kind == "numeric",
        }
        if kind == "constant":
            only = s.dropna().iloc[0] if s.notna().any() else None
            entry["flags"].append("constant")
            entry["note"] = f"Constant: every value is {only!r}. Excluded from the checks."
        elif kind == "id":
            entry["flags"].append("id")
            entry["note"] = "Looks like an ID (a unique value per row). Excluded from the checks."
        elif kind == "empty":
            entry["flags"].append("empty")
            entry["note"] = "No values at all."
        elif missing / max(1, n) > 0.2:
            entry["flags"].append("many_missing")
            entry["note"] = f"{entry['missing_pct']}% of values are missing."
        rows.append(entry)
    return rows


def _row_label(df: pd.DataFrame, i: int, id_col: Optional[str]) -> str:
    return str(df[id_col].iloc[i]) if id_col else f"row {i + 1}"


def scan_frame(df: pd.DataFrame, *, seed: int = 42) -> QualityResult:
    """Profile ``df`` and flag rows; ``df`` itself is not modified."""
    df = df.reset_index(drop=True)
    n = len(df)
    profile = _profile(df)
    kind = {p["column"]: p["type"] for p in profile}
    id_cols = [p["column"] for p in profile if p["type"] == "id"]
    id_col = next(iter(id_cols), None)
    numeric = [p["column"] for p in profile if p["type"] == "numeric"]
    notes: List[str] = []
    flags = {name: np.zeros(n, dtype=bool) for name in FLAG_COLUMNS}
    reasons: List[List[str]] = [[] for _ in range(n)]
    findings: List[Dict[str, Any]] = []

    def add(i: int, check: str, column: Optional[str], reason: str, value: Any = None) -> None:
        reasons[i].append(reason)
        if len(findings) < MAX_FINDINGS:
            findings.append({"row": int(i) + 1, "id": _row_label(df, i, id_col), "check": check, "column": column,
                             "value": None if value is None else (value if isinstance(value, str) else float(value)), "reason": reason})

    # exact and near duplicates, ignoring ID and constant columns
    content = [c for c in df.columns if kind[str(c)] not in ("id", "constant", "empty")]
    n_dup = n_near = 0
    if content and n > 1:
        dup = df[content].astype(str).duplicated(keep="first").to_numpy()
        first_of = df[content].astype(str).apply(tuple, axis=1)
        first_row = {}
        for i, key in enumerate(first_of):
            first_row.setdefault(key, i)
        for i in np.flatnonzero(dup):
            flags["dq_duplicate"][i] = True
            add(i, "duplicate", None, f"Identical to {_row_label(df, first_row[first_of.iloc[i]], id_col)} in every column except IDs.")
        n_dup = int(dup.sum())
        if len(numeric) >= 2 and n <= MULTIVARIATE_MAX_ROWS:
            from sklearn.neighbors import NearestNeighbors

            x = df[numeric].apply(pd.to_numeric, errors="coerce")
            x = (x - x.median()) / x.std(ddof=0).replace(0, 1)
            x = x.fillna(0.0).to_numpy()
            dist, idx = NearestNeighbors(n_neighbors=2).fit(x).kneighbors(x)
            rms = dist[:, 1] / np.sqrt(x.shape[1])
            for i in np.flatnonzero((rms <= NEAR_DUPLICATE_EPS) & ~dup):
                j = int(idx[i, 1])
                if flags["dq_duplicate"][j] or dup[i]:
                    continue
                other = df[content].astype(str).iloc[j].tolist() == df[content].astype(str).iloc[i].tolist()
                if other:
                    continue
                flags["dq_near_duplicate"][i] = True
                add(i, "near_duplicate", None,
                    f"Nearly identical to {_row_label(df, j, id_col)}: every numeric value is within "
                    f"{NEAR_DUPLICATE_EPS} standard deviations.")
            n_near = int(flags["dq_near_duplicate"].sum())

    # univariate outliers: robust z-score from the median and MAD
    robust: Dict[str, pd.Series] = {}
    for c in numeric:
        v = pd.to_numeric(df[c], errors="coerce")
        med = float(v.median())
        mad = float((v - med).abs().median())
        if mad == 0:
            notes.append(f"{c}: more than half of the values are identical (MAD = 0), so the outlier check is skipped.")
            continue
        z = (v - med) / (1.4826 * mad)
        robust[c] = z
        for i in np.flatnonzero((z.abs() > ROBUST_Z).fillna(False).to_numpy()):
            flags["dq_outlier"][i] = True
            side = "above" if z.iloc[i] > 0 else "below"
            add(i, "outlier", c, f"{c} = {_fmt(float(v.iloc[i]))} is {abs(float(z.iloc[i])):.1f} robust SDs {side} the median {_fmt(med)}.", v.iloc[i])

    # multivariate outliers: IsolationForest on the standardised numeric columns
    if len(robust) >= 2 and n >= 30:
        from sklearn.ensemble import IsolationForest

        cols = list(robust)
        x = pd.concat([pd.to_numeric(df[c], errors="coerce") for c in cols], axis=1)
        x = ((x - x.median()) / x.std(ddof=0).replace(0, 1)).fillna(0.0)
        sample = x if n <= MULTIVARIATE_MAX_ROWS else x.sample(MULTIVARIATE_MAX_ROWS, random_state=seed)
        forest = IsolationForest(n_estimators=200, random_state=seed).fit(sample.to_numpy())
        score = -forest.score_samples(x.to_numpy())  # higher = more unusual
        med = float(np.median(score))
        mad = float(np.median(np.abs(score - med)))
        if mad > 0:
            zs = (score - med) / (1.4826 * mad)
            for i in np.flatnonzero(zs > MULTIVARIATE_Z):
                if flags["dq_outlier"][i]:
                    continue  # already explained by a single column
                top = sorted(cols, key=lambda c: -abs(float(robust[c].iloc[i])))[:2]
                detail = ", ".join(f"{c} = {_fmt(float(pd.to_numeric(df[c], errors='coerce').iloc[i]))}" for c in top)
                flags["dq_multivariate_outlier"][i] = True
                add(i, "multivariate_outlier", None,
                    f"Unusual combination of {', '.join(cols)}: no single value is extreme, but together they differ from the "
                    f"other rows ({detail}).")

    # sign anomalies and range anomalies
    for c in numeric:
        v = pd.to_numeric(df[c], errors="coerce")
        nonzero = v[(v != 0) & v.notna()]
        if len(nonzero) >= 20:
            pos, neg = int((nonzero > 0).sum()), int((nonzero < 0).sum())
            for sign, major, minor, name in ((1, pos, neg, "positive"), (-1, neg, pos, "negative")):
                share = major / len(nonzero)
                if share >= SIGN_MAJORITY and 0 < minor <= max(1, int(0.05 * len(nonzero))):
                    other = "negative" if sign == 1 else "positive"
                    for i in np.flatnonzero(((v * sign) < 0).fillna(False).to_numpy()):
                        flags["dq_sign_anomaly"][i] = True
                        add(i, "sign_anomaly", c,
                            f"{c} = {_fmt(float(v.iloc[i]))} is {other}, but {share:.1%} of the non-zero values are {name}.", v.iloc[i])
        tokens = universal._name_tokens(c)
        if tokens & _FRACTION_TOKENS and v.notna().sum() >= 20:
            inside = ((v >= 0) & (v <= 1)).sum() / v.notna().sum()
            if inside >= RANGE_SHARE:
                for i in np.flatnonzero(((v < 0) | (v > 1)).fillna(False).to_numpy()):
                    flags["dq_range_anomaly"][i] = True
                    add(i, "range_anomaly", c, f"{c} = {_fmt(float(v.iloc[i]))} is outside 0-1, but {inside:.1%} of the values are inside it.", v.iloc[i])

    annotated = df.copy()
    annotated.insert(0, "source_row", np.arange(1, n + 1))
    for name in FLAG_COLUMNS:
        annotated[name] = flags[name]
    annotated["dq_any_flag"] = np.any([flags[k] for k in FLAG_COLUMNS], axis=0) if n else np.zeros(0, dtype=bool)
    annotated["dq_reasons"] = ["; ".join(r) for r in reasons]
    by_check: Dict[str, int] = {}
    for f in findings:
        by_check[f["check"]] = by_check.get(f["check"], 0) + 1
    if len(findings) >= MAX_FINDINGS:
        notes.append(f"Only the first {MAX_FINDINGS} findings are listed; the annotated file marks every flagged row.")
    summary = {
        "rows_flagged": int(annotated["dq_any_flag"].sum()),
        "duplicates": n_dup, "near_duplicates": n_near,
        "outlier_rows": int(flags["dq_outlier"].sum()), "multivariate_outlier_rows": int(flags["dq_multivariate_outlier"].sum()),
        "sign_anomaly_rows": int(flags["dq_sign_anomaly"].sum()), "range_anomaly_rows": int(flags["dq_range_anomaly"].sum()),
        "constant_columns": [p["column"] for p in profile if "constant" in p["flags"]],
        "id_columns": id_cols, "analysed_columns": numeric, "findings_by_check": by_check,
    }
    return QualityResult(n, int(df.shape[1]), profile, findings, summary, annotated, notes)


def render_report(result: QualityResult, file_name: str) -> str:
    esc = html.escape
    prof = "".join(
        f"<tr><td>{esc(p['column'])}</td><td>{esc(p['type'])}</td><td>{p['missing_pct']}%</td><td>{p['unique']}</td>"
        f"<td>{esc(', '.join(p['flags']) or '-')}</td><td>{esc(p.get('note', ''))}</td></tr>" for p in result.profile
    )
    rows = "".join(
        f"<tr><td>{f['row']}</td><td>{esc(str(f['id']))}</td><td>{esc(f['check'].replace('_', ' '))}</td><td>{esc(f['reason'])}</td></tr>"
        for f in result.findings[:300]
    )
    s = result.summary
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Data-quality scan: {esc(file_name)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#1F2937}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border:1px solid #D1D5DB;padding:4px 8px;text-align:left;vertical-align:top}}
th{{background:#F3F4F6}}.note{{background:#FEF3C7;border:1px solid #F59E0B;padding:10px 14px;border-radius:6px}}</style></head><body>
<h1>Data-quality scan</h1><p><b>File:</b> {esc(file_name)} &middot; {result.n_rows:,} rows &middot; {result.n_columns} columns</p>
<p class="note"><b>{esc(NOT_LABEL_DETECTION)}</b></p>
<h2>Summary</h2><ul><li>{s['rows_flagged']} row(s) flagged</li><li>{s['duplicates']} exact duplicate(s), {s['near_duplicates']} near-duplicate(s)</li>
<li>{s['outlier_rows']} univariate outlier row(s) (robust z &gt; {ROBUST_Z}), {s['multivariate_outlier_rows']} multivariate</li>
<li>{s['sign_anomaly_rows']} sign anomaly row(s), {s['range_anomaly_rows']} range anomaly row(s)</li>
<li>Constant columns: {esc(', '.join(s['constant_columns']) or 'none')}; ID columns: {esc(', '.join(s['id_columns']) or 'none')}</li></ul>
<h2>Columns</h2><table><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Flags</th><th>Note</th></tr>{prof}</table>
<h2>Flagged rows</h2><table><tr><th>Row</th><th>ID</th><th>Check</th><th>Why</th></tr>{rows or '<tr><td colspan=4>Nothing flagged.</td></tr>'}</table>
{''.join(f'<p>{esc(n)}</p>' for n in result.notes)}
<p>The original file was not changed. The annotated copy has one <code>dq_*</code> column per check and a <code>dq_reasons</code> column.</p>
</body></html>"""


def write_outputs(result: QualityResult, out_dir: Path, file_name: str) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"annotated_csv": out_dir / "annotated.csv", "report_html": out_dir / "report.html", "result_json": out_dir / "quality.json"}
    result.annotated.to_csv(paths["annotated_csv"], index=False, encoding="utf-8")
    paths["report_html"].write_text(render_report(result, file_name), encoding="utf-8")
    paths["result_json"].write_text(json.dumps({**result.to_dict(max_findings=MAX_FINDINGS), "file_name": file_name}, default=str), encoding="utf-8")
    return paths


def scan_file(path: str | Path, out_dir: str | Path, *, header: Optional[bool] = None, inspection: Any = None) -> QualityResult:
    """Scan a file (any supported format) and write the annotated CSV, HTML report and JSON to ``out_dir``."""
    insp = inspection or universal.inspect_file(path, header=header)
    if insp.n_rows < 5:
        raise universal.InputError(f"The file has only {insp.n_rows} row(s); a data-quality scan needs at least 5.")
    result = scan_frame(insp.dataframe)
    write_outputs(result, Path(out_dir), insp.path.name)
    return result
