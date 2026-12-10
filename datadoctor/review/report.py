"""Readable audit report for a run directory (P4): ``report.html`` and ``report.md``.

The HTML is self-contained (inline CSS and SVG, no scripts, fonts or images from
the network) so it opens offline and can be mailed as one file. Every number in
it is read from the run directory.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

TOP_SUSPECTS = 50
HYGIENE_EXAMPLES = 25
TEXT_CHARS = 280
PAIR_TEXT_CHARS = 140
FLAGGED_BUCKETS = ("auto_flag", "llm_judge", "human_queue")
BUCKET_ORDER = ("auto_flag", "llm_judge", "human_queue", "auto_clear", "too_rare_to_score")
BUCKET_LABELS = {
    "auto_flag": "Auto-flagged (likely wrong)",
    "llm_judge": "Sent to LLM judge",
    "human_queue": "Human review queue",
    "auto_clear": "Auto-cleared",
    "too_rare_to_score": "Too rare to score",
    "test_split": "Test split (not scored)",
}
# Bucket colours from the frontend brief (Part D3), so the report matches the app.
BUCKET_COLOURS = {
    "auto_flag": "#C0392B",
    "llm_judge": "#2F6FB5",
    "human_queue": "#D9822B",
    "auto_clear": "#2E8B57",
}
NEUTRAL = "#9AA5B1"
ISSUE_LABELS = {
    "exact_dup": "Exact duplicates",
    "near_dup": "Near-duplicates",
    "cross_split_leak": "Train/test leakage",
    "label_conflict": "Label conflicts (duplicates with different labels)",
}
MOCK_BADGE = "Mock LLM (placeholder)"

CSS = """
:root{--bg:#F6F8FB;--card:#FFFFFF;--border:#E3E8EF;--text:#1F2937;--muted:#6B7280;--navy:#0B2A5B;--blue:#2F6FB5;
--flag:#C0392B;--human:#D9822B;--clear:#2E8B57;--neutral:#9AA5B1}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 "Inter","Source Sans 3",system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:32px 24px 64px}
header h1{margin:0 0 4px;font-size:24px;color:var(--navy)}
header p{margin:0;color:var(--muted)}
section{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:20px 24px;margin-top:20px}
h2{margin:0 0 12px;font-size:17px;color:var(--navy)}
h3{margin:16px 0 8px;font-size:14px}
.stats{display:flex;flex-wrap:wrap;gap:12px}
.stat{border:1px solid var(--border);border-radius:8px;padding:12px 16px;min-width:170px}
.stat .v{font-size:22px;font-weight:600;color:var(--navy);font-variant-numeric:tabular-nums}
.stat .l{color:var(--muted);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--muted);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.muted{color:var(--muted)}
.warn{border-left:3px solid var(--human);padding:6px 10px;margin:6px 0;background:#FDF6EF}
.badge{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;font-weight:600;white-space:nowrap}
.badge.mock{background:#FDF0E3;color:#8A4B12;border:1px solid #F0C9A0}
.badge.live{background:#E8F0FA;color:var(--blue);border:1px solid #BCD2EE}
.badge.probe{background:#EEF1F5;color:#4B5563;border:1px solid var(--border)}
.badge.est{background:#EEF1F5;color:#4B5563;border:1px solid var(--border);margin-left:6px}
.chart{display:flex;gap:32px;flex-wrap:wrap;align-items:flex-start}
.chart svg{max-width:100%}
code{font-size:12px}
@media print{body{background:#fff}section{break-inside:avoid}}
"""


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _clip(text: Any, n: int) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _pct(x: Optional[float], digits: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.{digits}f}%"


def _md_cell(value: Any) -> str:
    return " ".join(str("" if value is None else value).split()).replace("|", "\\|")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _html_table(headers: Sequence[Tuple[str, bool]], rows: Sequence[Sequence[str]]) -> str:
    """``headers`` = (title, numeric); cells are already-escaped HTML."""
    head = "".join(f'<th class="n">{_esc(h)}</th>' if num else f"<th>{_esc(h)}</th>" for h, num in headers)
    body = "".join(
        "<tr>" + "".join(f'<td class="n">{c}</td>' if headers[i][1] else f"<td>{c}</td>" for i, c in enumerate(row)) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _bar_path(x0: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """Bar with a rounded data end and a square baseline end."""
    if w <= r:
        return f"M{x0:.1f},{y:.1f}h{max(w, 0.5):.1f}v{h:.1f}h{-max(w, 0.5):.1f}z"
    return (
        f"M{x0:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}"
        f"a{r},{r} 0 0 1 {-r},{r}h{-(w - r):.1f}z"
    )


def bucket_chart_svg(counts: Dict[str, int]) -> str:
    """Horizontal bars, one per routing bucket, labelled directly (no legend needed)."""
    items = [(b, int(counts.get(b, 0))) for b in BUCKET_ORDER if b in counts]
    items += [(b, int(v)) for b, v in counts.items() if b not in BUCKET_ORDER]
    if not items:
        return ""
    total = sum(v for _, v in items) or 1
    label_w, bar_w, value_w, row_h, bar_h = 190, 300, 110, 30, 18
    width, height = label_w + bar_w + value_w, row_h * len(items) + 8
    vmax = max(v for _, v in items) or 1
    parts = [
        f'<svg role="img" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'aria-label="Training rows per routing bucket">'
    ]
    for k, (bucket, value) in enumerate(items):
        y = 4 + k * row_h
        w = bar_w * value / vmax
        colour = BUCKET_COLOURS.get(bucket, NEUTRAL)
        label = BUCKET_LABELS.get(bucket, bucket)
        share = 100.0 * value / total
        parts.append(
            f'<g><title>{_esc(label)}: {value:,} rows ({share:.1f}%)</title>'
            f'<rect x="0" y="{y}" width="{width}" height="{row_h - 4}" fill="transparent"/>'
            f'<text x="{label_w - 10}" y="{y + bar_h - 4}" text-anchor="end" font-size="12" fill="#6B7280">{_esc(label)}</text>'
            f'<path d="{_bar_path(label_w, y, w, bar_h)}" fill="{colour}"/>'
            f'<text x="{label_w + w + 6:.1f}" y="{y + bar_h - 4}" font-size="12" fill="#1F2937">{value:,} ({share:.1f}%)</text></g>'
        )
    parts.append(f'<line x1="{label_w}" y1="0" x2="{label_w}" y2="{height}" stroke="#E3E8EF"/></svg>')
    return "".join(parts)


def _llm_badge(source: str, provider: str) -> str:
    if source == "mock":
        return f'<span class="badge mock">{MOCK_BADGE}</span>'
    if source == "live":
        return f'<span class="badge live">Live LLM ({_esc(provider)})</span>'
    return '<span class="badge probe">Probe</span>'


def _md_badge(source: str, provider: str) -> str:
    return {"mock": f"**{MOCK_BADGE}**", "live": f"Live LLM ({provider})"}.get(source, "Probe")


def _latest_human(decisions: Sequence[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    latest: Dict[int, Dict[str, Any]] = {}
    for d in sorted(decisions, key=lambda d: int(d["decision_id"])):
        latest[int(d["sample_id"])] = d
    return latest


def _file_size(path: Path) -> str:
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def build_report_files(
    *,
    run: Dict[str, Any],
    scores: Optional[pd.DataFrame],
    hygiene: pd.DataFrame,
    decisions: Sequence[Dict[str, Any]],
    exports: Path,
    hide_ground_truth: bool = False,
) -> Dict[str, Path]:
    """Write report.html / report.md (or report_real_use.* with ``hide_ground_truth``: a Benchmark
    run viewed in Real-Use mode, with every ground-truth figure left out)."""
    exports = Path(exports)
    exports.mkdir(parents=True, exist_ok=True)
    audit_log_path = exports / "audit_log.json"
    audit_log = json.loads(audit_log_path.read_text(encoding="utf-8")) if audit_log_path.exists() else None
    provider = str(run.get("llm_provider_effective") or run.get("llm_provider") or "none")
    input_info = run.get("input") or {}
    validation = run.get("validation") or {}
    is_audit = scores is not None
    benchmark = (not hide_ground_truth and run.get("mode") == "benchmark" and bool(run.get("has_ground_truth"))
                 and is_audit and "true_label_name" in scores)
    real_use_view = hide_ground_truth or run.get("mode") == "real-use"

    h: List[str] = []  # HTML body parts
    m: List[str] = []  # Markdown parts
    title = f"DataDoctor {'audit' if is_audit else 'hygiene'} report: {input_info.get('file_name') or run.get('dataset_name')}"
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sub = f"Run {run.get('run_id')} · created {str(run.get('created_at', ''))[:19].replace('T', ' ')} · report generated {generated}"
    mode_note = ("Real-Use mode: no ground truth is used; noise figures are estimates." if real_use_view
                 else "Benchmark mode: ground-truth labels are known for this data.")
    h.append(f"<header><h1>{_esc(title)}</h1><p>{_esc(sub)}</p><p>{_esc(mode_note)}</p></header>")
    m += [f"# {title}", "", sub, "", mode_note, ""]

    # --- Dataset summary -------------------------------------------------------------
    stats: List[Tuple[str, str]] = [("Rows audited", f"{int(run.get('n_rows', 0)):,}")]
    if is_audit:
        stats += [
            ("Training rows", f"{int(run.get('n_train', 0)):,}"),
            ("Test rows", f"{int(run.get('n_test', 0)):,}"),
            ("Classes", f"{len(run.get('class_names', [])):,}"),
            ("Rows scored", f"{int(run.get('n_scored', 0)):,}"),
        ]
    h.append("<section><h2>Dataset summary</h2><div class='stats'>" + "".join(
        f"<div class='stat'><div class='v'>{_esc(v)}</div><div class='l'>{_esc(l)}</div></div>" for l, v in stats) + "</div>")
    m += ["## Dataset summary", "", _md_table(["Measure", "Value"], stats), ""]
    facts = [
        ("Input file", input_info.get("file_name")),
        ("Format", input_info.get("format")),
        ("Encoding", input_info.get("encoding")),
        ("Rows in file", validation.get("rows_read", input_info.get("rows_in_file"))),
        ("Rows kept", validation.get("rows_kept")),
        ("Input SHA-256", input_info.get("sha256")),
    ]
    facts = [(k, v) for k, v in facts if v is not None]
    h.append(_html_table([("Input", False), ("", False)], [[_esc(k), f"<code>{_esc(v)}</code>" if k == "Input SHA-256" else _esc(v)] for k, v in facts]))
    m += [_md_table(["Input", ""], facts), ""]
    counts = validation.get("class_counts") or {}
    if counts:
        rows = sorted(counts.items(), key=lambda kv: -int(kv[1]))
        h.append("<h3>Rows per class</h3>" + _html_table([("Class", False), ("Rows", True)], [[_esc(k), f"{int(v):,}"] for k, v in rows]))
        m += ["### Rows per class", "", _md_table(["Class", "Rows"], rows), ""]
    warnings = list(run.get("warnings") or [])
    if warnings:
        h.append("<h3>Validation warnings</h3>" + "".join(f"<div class='warn'>{_esc(w)}</div>" for w in warnings))
        m += ["### Validation warnings", ""] + [f"- {w}" for w in warnings] + [""]
    rare = run.get("rare_classes") or {}
    if rare:
        n_rare_rows = int((scores["route_bucket"] == "too_rare_to_score").sum()) if is_audit else 0
        note = (f"{len(rare)} class(es) had fewer than 2 training rows and were not scored; "
                f"their {n_rare_rows} row(s) are marked too_rare_to_score.")
        h.append(f"<h3>Classes too rare to score</h3><p>{_esc(note)}</p>" +
                 _html_table([("Class", False), ("Training rows", True)], [[_esc(k), str(int(v))] for k, v in rare.items()]))
        m += ["### Classes too rare to score", "", note, "", _md_table(["Class", "Training rows"], list(rare.items())), ""]
    h.append("</section>")

    if is_audit:
        # --- Noise estimate and routing ---------------------------------------------
        train = scores[scores["split"] == "train"]
        scored = scores[scores["scored"]] if "scored" in scores else train
        est = run.get("estimated_noise_rate")
        n_scored = int(run.get("n_scored", len(scored)))
        judge = run.get("llm_judge") or {}
        usage = judge.get("usage") or {}
        calls = int(usage.get("calls", 0))
        cache_hits = int(usage.get("cache_hits", 0))
        llm_rows = int((scores["llm_source"] != "none").sum())
        cap_fraction = float((run.get("settings") or {}).get("budget_cap_fraction", 0.02))
        noise_stats = [("Estimated label-noise rate", _pct(est), "estimate")]
        if benchmark:
            noise_stats.append(("Measured noise rate (ground truth)", _pct(float(train["is_noisy"].mean()) if len(train) else None), ""))
        noise_stats += [
            ("LLM judgements / rows scored", f"{llm_rows:,} / {n_scored:,}", ""),
            ("Share of rows sent to the LLM", _pct(llm_rows / n_scored if n_scored else None, 2), f"cap {cap_fraction * 100:.0f}%"),
            ("New LLM calls (cache hits)", f"{calls:,} ({cache_hits:,})", ""),
        ]
        if provider != "none" and judge:
            noise_stats += [
                ("LLM tokens in / out", f"{int(usage.get('input_tokens', 0)):,} / {int(usage.get('output_tokens', 0)):,}", ""),
                ("Virtual cost", f"${float(usage.get('virtual_cost_usd', 0.0)):.4f}", str(judge.get("model_id") or provider)),
            ]
        h.append("<section><h2>Estimated noise and routing</h2><div class='stats'>" + "".join(
            f"<div class='stat'><div class='v'>{_esc(v)}</div><div class='l'>{_esc(l)}"
            + (f"<span class='badge est'>{_esc(tag)}</span>" if tag else "") + "</div></div>" for l, v, tag in noise_stats) + "</div>")
        m += ["## Estimated noise and routing", "", _md_table(["Measure", "Value", "Note"], noise_stats), ""]
        if judge.get("disabled_reason"):
            h.append(f"<div class='warn'>LLM judge disabled: {_esc(judge['disabled_reason'])}</div>")
            m += [f"> LLM judge disabled: {judge['disabled_reason']}", ""]
        if provider == "mock" and llm_rows:
            note = f"LLM rationales in this run come from the mock client. They are labelled {MOCK_BADGE} and are not real judgements."
            h.append(f"<div class='warn'>{_esc(note)}</div>")
            m += [f"> **{note}**", ""]
        bucket_counts = {str(k): int(v) for k, v in (run.get("bucket_counts") or {}).items()}
        total_b = sum(bucket_counts.values()) or 1
        ordered = [b for b in BUCKET_ORDER if b in bucket_counts] + [b for b in bucket_counts if b not in BUCKET_ORDER]
        brows = [(BUCKET_LABELS.get(b, b), b, bucket_counts[b], f"{100.0 * bucket_counts[b] / total_b:.1f}%") for b in ordered]
        h.append("<h3>Training rows per routing bucket</h3><div class='chart'>" + bucket_chart_svg(bucket_counts) + "<div style='flex:1;min-width:280px'>"
                 + _html_table([("Bucket", False), ("Rows", True), ("Share", True)],
                               [[f"{_esc(l)} <span class='muted'>({_esc(b)})</span>", f"{c:,}", s] for l, b, c, s in brows]) + "</div></div></section>")
        m += ["### Training rows per routing bucket", "", _md_table(["Bucket", "Code", "Rows", "Share"], brows), ""]

        # --- Top suspected errors -----------------------------------------------------
        top = scored.sort_values("fused_score", ascending=False).head(TOP_SUSPECTS)
        headers = [("#", True), ("Sample", True), ("Text", False), ("Given label", False), ("Suggestion", False), ("Conf.", True), ("Source", False), ("Rationale", False)]
        md_headers = ["#", "Sample", "Text", "Given label", "Suggestion", "Conf.", "Source", "Rationale"]
        if benchmark:
            headers.insert(4, ("True label", False))
            md_headers.insert(4, "True label")
        hrows, mrows = [], []
        for rank, (_, r) in enumerate(top.iterrows(), start=1):
            src = str(r.get("llm_source", "none")) if str(r.get("suggestion_source")) == "llm" else "probe"
            conf = r.get("suggestion_confidence")
            conf_s = "" if pd.isna(conf) else f"{float(conf):.2f}"
            rationale = str(r.get("llm_rationale") or "")
            hr = [str(rank), str(int(r["sample_id"])), _esc(_clip(r["text"], TEXT_CHARS)), _esc(r["given_label_name"]),
                  _esc(r.get("suggested_label_name", "")), conf_s, _llm_badge(src, provider), _esc(_clip(rationale, 200))]
            mr = [rank, int(r["sample_id"]), _clip(r["text"], TEXT_CHARS), r["given_label_name"], r.get("suggested_label_name", ""),
                  conf_s, _md_badge(src, provider), _clip(rationale, 200)]
            if benchmark:
                hr.insert(4, _esc(r.get("true_label_name", "")))
                mr.insert(4, r.get("true_label_name", ""))
            hrows.append(hr)
            mrows.append(mr)
        intro = f"The {len(top)} scored training rows with the highest fused suspicion score, most suspicious first."
        h.append(f"<section><h2>Top {len(top)} suspected label errors</h2><p class='muted'>{_esc(intro)}</p>" + _html_table(headers, hrows) + "</section>")
        m += [f"## Top {len(top)} suspected label errors", "", intro, "", _md_table(md_headers, mrows), ""]

    # --- Hygiene ------------------------------------------------------------------------
    h.append("<section><h2>Data hygiene</h2>")
    m += ["## Data hygiene", ""]
    if hygiene is None or hygiene.empty:
        h.append("<p>No exact duplicates, near-duplicates, train/test leakage or label conflicts were found.</p>")
        m += ["No exact duplicates, near-duplicates, train/test leakage or label conflicts were found.", ""]
    else:
        issue_counts = hygiene["issue"].value_counts().to_dict()
        crow = [(ISSUE_LABELS.get(k, k), k, int(v)) for k, v in sorted(issue_counts.items(), key=lambda kv: list(ISSUE_LABELS).index(kv[0]) if kv[0] in ISSUE_LABELS else 99)]
        h.append(_html_table([("Finding", False), ("Code", False), ("Pairs", True)], [[_esc(a), f"<code>{_esc(b)}</code>", f"{c:,}"] for a, b, c in crow]))
        m += [_md_table(["Finding", "Code", "Pairs"], crow), ""]
        ex = hygiene.head(HYGIENE_EXAMPLES)
        labelled = "label_name_i" in hygiene
        eh = [("Finding", False), ("Sample i", True), ("Sample j", True), ("Splits", False)] + ([("Labels", False)] if labelled else []) + [("Similarity", True), ("Text i", False), ("Text j", False)]
        er, mr2 = [], []
        for _, r in ex.iterrows():
            labels = f"{r['label_name_i']} / {r['label_name_j']}" if labelled else None
            row = [ISSUE_LABELS.get(r["issue"], r["issue"]), int(r["sample_id_i"]), int(r["sample_id_j"]), f"{r['split_i']} / {r['split_j']}"]
            row += ([labels] if labelled else []) + [f"{float(r['similarity']):.3f}", _clip(r.get("text_i", ""), PAIR_TEXT_CHARS), _clip(r.get("text_j", ""), PAIR_TEXT_CHARS)]
            er.append([_esc(c) for c in row])
            mr2.append(row)
        more = f"First {len(ex)} of {len(hygiene)} findings; all are in hygiene.csv."
        h.append(f"<h3>Examples</h3><p class='muted'>{_esc(more)}</p>" + _html_table(eh, er))
        m += ["### Examples", "", more, "", _md_table([t for t, _ in eh], mr2), ""]
    h.append("</section>")

    # --- Review progress and export ------------------------------------------------------
    if is_audit:
        latest = _latest_human(decisions)
        flagged = scores[scores["route_bucket"].isin(FLAGGED_BUCKETS)]
        reviewed_flagged = int(flagged["sample_id"].isin([s for s, d in latest.items() if d["decision"] != "skip"]).sum())
        by_type: Dict[str, int] = {}
        for d in latest.values():
            by_type[d["decision"]] = by_type.get(d["decision"], 0) + 1
        prog = [
            ("Decisions recorded (all history)", f"{len(decisions):,}"),
            ("Samples with a decision", f"{len(latest):,}"),
            ("Flagged rows reviewed", f"{reviewed_flagged:,} of {len(flagged):,}"),
        ] + [(f"Latest decision: {k}", f"{v:,}") for k, v in sorted(by_type.items())]
        h.append("<section><h2>Review progress</h2>" + _html_table([("Measure", False), ("Value", True)], [[_esc(a), _esc(b)] for a, b in prog]))
        m += ["## Review progress", "", _md_table(["Measure", "Value"], prog), ""]
        if audit_log:
            s = audit_log.get("summary", {})
            ex_rows = [
                ("Policy", audit_log.get("policy")),
                ("Rule", audit_log.get("policy_rule")),
                ("Rows exported", f"{s.get('rows_exported', 0):,} of {s.get('rows_in_run', 0):,}"),
                ("Rows dropped by hygiene flags", f"{s.get('rows_dropped', 0):,}"),
                ("Labels changed", f"{s.get('rows_changed', 0):,}"),
            ] + [(f"Changed by: {k}", f"{v:,}") for k, v in sorted((s.get("changed_by_source") or {}).items())]
            h.append("<h3>Latest export</h3>" + _html_table([("Export", False), ("", False)], [[_esc(a), _esc(b)] for a, b in ex_rows])
                     + "".join(f"<div class='warn'>{_esc(w)}</div>" for w in audit_log.get("warnings", [])))
            m += ["### Latest export", "", _md_table(["Export", ""], ex_rows), ""] + [f"> {w}" for w in audit_log.get("warnings", [])] + [""]
        else:
            h.append("<p class='muted'>No corrected dataset has been exported yet.</p>")
            m += ["No corrected dataset has been exported yet.", ""]
        h.append("</section>")

    # --- Output files and settings ---------------------------------------------------
    stem = "report_real_use" if hide_ground_truth else "report"
    own = {f"{stem}.html", f"{stem}.md"}
    names = sorted({p.name for p in exports.iterdir() if p.is_file() and not p.name.startswith("report_real_use")} | own)
    frows = [(n, _file_size(exports / n) if (exports / n).exists() and n not in own else "") for n in names]
    h.append("<section><h2>Output files</h2><p class='muted'>In the run's <code>exports/</code> folder.</p>"
             + _html_table([("File", False), ("Size", True)], [[f"<code>{_esc(n)}</code>", _esc(s)] for n, s in frows]))
    m += ["## Output files", "", "In the run's `exports/` folder.", "", _md_table(["File", "Size"], frows), ""]
    settings = run.get("settings") or {}
    srows = [
        ("Mode", run.get("mode")),
        ("Backbones (A / B)", " / ".join(str(v) for v in (run.get("backbones") or {}).values()) or settings.get("backbone_a")),
        ("Profile", run.get("profile")),
        ("Router", settings.get("router_mode")),
        ("LLM budget cap", None if not settings else f"{float(settings.get('budget_cap_fraction', 0)) * 100:.0f}% of scored rows"),
        ("LLM provider (requested / used)", None if not is_audit else f"{run.get('llm_provider')} / {provider}"),
        ("k-NN k", settings.get("knn_k")),
        ("RRF kappa", settings.get("rrf_kappa")),
        ("OOF folds", run.get("oof_folds")),
        ("Map projection", run.get("coords_method")),
        ("Seed", settings.get("seed")),
        ("Column mapping", json.dumps({k: v for k, v in (run.get("column_mapping") or {}).items() if v}, ensure_ascii=False) or None),
    ] + [(f"Version: {k}", v) for k, v in (run.get("versions") or {}).items()]
    srows = [(k, v) for k, v in srows if v not in (None, "")]
    h.append("<h3>Settings used</h3>" + _html_table([("Setting", False), ("Value", False)], [[_esc(k), _esc(v)] for k, v in srows]) + "</section>")
    m += ["### Settings used", "", _md_table(["Setting", "Value"], srows), ""]

    doc = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_esc(title)}</title><style>{CSS}</style></head><body><main>" + "".join(h) + "</main></body></html>"
    )
    paths = {"report_html": exports / f"{stem}.html", "report_md": exports / f"{stem}.md"}
    paths["report_html"].write_text(doc, encoding="utf-8")
    paths["report_md"].write_text("\n".join(m).rstrip() + "\n", encoding="utf-8")
    return paths
