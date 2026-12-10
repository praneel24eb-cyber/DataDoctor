"""Review workflow: queue, sample inspector ("why was this flagged?"), neighbours, embedding map, decisions."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from datadoctor import service
from datadoctor.api.core import Filters, RunContext, json_safe, paginate, records, stratified_sample
from datadoctor.api.models import (
    DecisionIn, DecisionPage, DecisionRecord, EmbeddingMap, MapPoint, Neighbour, NeighbourList, QueueItem, QueuePage,
    QueuePosition, Sample, ViewEvidence,
)
from datadoctor.api.routers import get_ctx, shows_truth

router = APIRouter(prefix="/api/{ds}", tags=["review"])

QUEUE_SORTS = ["fused_score", "u_rrf", "fused_rank", "suggestion_confidence", "llm_confidence", "sample_id", "given_label_name",
               "route_bucket", "decision_status"]
TEXT_PREVIEW = 300
MAP_FLAGGED = ("auto_flag", "llm_judge")
BUCKET_REASON = {
    "auto_flag": "The views agree strongly that this label looks wrong, so it was flagged automatically.",
    "llm_judge": "The views disagree about this row, so it was one of the few sent to the LLM judge (within the call budget).",
    "human_queue": "It scored above the review threshold but was not clear-cut, so it waits for a person.",
    "auto_clear": "The views agree the label looks fine, so it was cleared automatically.",
    "too_rare_to_score": "Its class has fewer than 2 training rows, so it could not be scored.",
    "test_split": "Test-split rows are not scored; they are kept for evaluation.",
}


def _name(ctx: RunContext, idx: Any) -> Optional[str]:
    if idx is None or (isinstance(idx, float) and np.isnan(idx)) or pd.isna(idx):
        return None
    names = ctx.class_names
    i = int(idx)
    return names[i] if 0 <= i < len(names) else None


def _queue_frame(ctx: RunContext, request: Request) -> pd.DataFrame:
    s = ctx.require_audit()
    s = s[s["split"] == "train"]
    return Filters.from_request(request).apply(s)


def _hygiene_flags(ctx: RunContext) -> Dict[int, List[str]]:
    h = ctx.hygiene
    if h is None or h.empty:
        return {}
    out: Dict[int, set] = {}
    for col in ("sample_id_i", "sample_id_j"):
        for sid, issue in zip(h[col].astype(int).to_numpy(), h["issue"].astype(str).to_numpy()):
            out.setdefault(int(sid), set()).add(issue)
    return {k: sorted(v) for k, v in out.items()}


def _item(ctx: RunContext, r: Dict[str, Any], truth: bool, flags: Optional[Dict[int, List[str]]] = None) -> QueueItem:
    text = str(r["text"])
    item = {
        "sample_id": r["sample_id"], "source_id": ctx.source_ids.get(int(r["sample_id"])), "text": text if len(text) <= TEXT_PREVIEW else text[: TEXT_PREVIEW - 1] + "…",
        "split": r["split"], "given_label": r["given_label"], "given_label_name": r["given_label_name"],
        "suggested_label": r.get("suggested_label"), "suggested_label_name": r.get("suggested_label_name") or None,
        "suggestion_source": r.get("suggestion_source") or None, "suggestion_confidence": r.get("suggestion_confidence"),
        "llm_source": r.get("llm_source") or "none", "llm_origin": r.get("llm_origin") or None, "route_bucket": r["route_bucket"], "fused_score": r.get("fused_score"),
        "fused_rank": r.get("fused_rank"), "u_rrf": r.get("u_rrf"), "decision_status": r["decision_status"],
        "final_label": r.get("final_label"), "final_label_name": _name(ctx, r.get("final_label")),
        "hygiene_issues": (flags or {}).get(int(r["sample_id"]), []),
    }
    if truth:
        item.update(true_label=r.get("true_label"), true_label_name=r.get("true_label_name"), is_noisy=r.get("is_noisy"))
    return QueueItem(**item)


@router.get("/queue", response_model=QueuePage)
def queue(ds: str, request: Request, page: int = 1, page_size: int = Query(50, le=500), sort: Optional[str] = None,
          order: str = "desc") -> QueuePage:
    ctx = get_ctx(request, ds)
    s = _queue_frame(ctx, request)
    filters_wo_bucket = Filters.from_request(request)
    filters_wo_bucket.buckets = []
    base = filters_wo_bucket.apply(ctx.scores[ctx.scores["split"] == "train"])
    page_df, total = paginate(s, page=page, page_size=page_size, sort=sort, order=order, allowed_sort=QUEUE_SORTS,
                              default_sort="fused_score")
    truth = shows_truth(request, ctx)
    flags = _hygiene_flags(ctx)
    return QueuePage(items=[_item(ctx, r, truth, flags) for r in records(page_df)], total=total, page=page, page_size=page_size,
                     bucket_counts={str(k): int(v) for k, v in base["route_bucket"].value_counts().items()},
                     status_counts={str(k): int(v) for k, v in s["decision_status"].value_counts().items()})


@router.get("/queue/position", response_model=QueuePosition)
def queue_position(ds: str, request: Request, sample_id: int, sort: Optional[str] = None, order: str = "desc") -> QueuePosition:
    ctx = get_ctx(request, ds)
    s = _queue_frame(ctx, request)
    paginate(s, page=1, page_size=1, sort=sort, order=order, allowed_sort=QUEUE_SORTS, default_sort="fused_score")  # validates sort
    key = sort or "fused_score"
    ascending = (order or "desc").lower() == "asc" if sort else False
    s = s.sort_values(key, ascending=ascending, kind="mergesort", na_position="last")
    ids = s["sample_id"].to_numpy()
    status = s["decision_status"].to_numpy()
    hits = np.flatnonzero(ids == sample_id)
    if not len(hits):
        first_unreviewed = np.flatnonzero(status == "unreviewed")
        return QueuePosition(sample_id=sample_id, index=None, total=int(len(ids)), prev_id=None,
                             next_id=int(ids[0]) if len(ids) else None,
                             next_unreviewed_id=int(ids[first_unreviewed[0]]) if len(first_unreviewed) else None)
    i = int(hits[0])
    after = np.flatnonzero(status[i + 1:] == "unreviewed")
    before = np.flatnonzero(status[:i] == "unreviewed")
    nxt_unrev = int(ids[i + 1 + after[0]]) if len(after) else (int(ids[before[0]]) if len(before) else None)
    return QueuePosition(sample_id=sample_id, index=i, total=int(len(ids)), prev_id=int(ids[i - 1]) if i > 0 else None,
                         next_id=int(ids[i + 1]) if i + 1 < len(ids) else None, next_unreviewed_id=nxt_unrev)


def _neighbours(ctx: RunContext, sid: int) -> List[Neighbour]:
    if ctx.neighbours is None or ctx.neighbours.empty:
        return []
    nb = ctx.neighbours[ctx.neighbours["sample_id"] == sid].sort_values("rank")
    if nb.empty:
        return []
    s = ctx.scores.set_index("sample_id")
    out = []
    for r in records(nb):
        nid = int(r["neighbour_id"])
        out.append(Neighbour(rank=r["rank"], sample_id=nid, similarity=r["similarity"], label=r["neighbour_label"],
                             label_name=r["neighbour_label_name"], text=str(s.at[nid, "text"]) if nid in s.index else "",
                             route_bucket=str(s.at[nid, "route_bucket"]) if nid in s.index else None))
    return out


@router.get("/neighbours/{sample_id}", response_model=NeighbourList)
def neighbours(ds: str, sample_id: int, request: Request) -> NeighbourList:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    if not (s["sample_id"] == sample_id).any():
        raise HTTPException(404, f"Sample {sample_id} is not in this audit.")
    items = _neighbours(ctx, sample_id)
    given = int(s.loc[s["sample_id"] == sample_id, "given_label"].iloc[0])
    return NeighbourList(sample_id=sample_id, items=items, agreeing_with_given=sum(1 for n in items if n.label == given))


def _pct(u: Any) -> str:
    return "n/a" if u is None else f"{float(u):.2f}"


def _evidence(r: Dict[str, Any], nbs: List[Neighbour]) -> List[ViewEvidence]:
    given = r["given_label_name"]
    p = r.get("p_given_label")
    disagree = [n for n in nbs if n.label_name != given]
    other = pd.Series([n.label_name for n in disagree]).mode().iloc[0] if disagree else None
    v2_text = (f"{len(disagree)} of its {len(nbs)} nearest neighbours (backbone A) are labelled differently"
               + (f", mostly '{other}'." if other else ".")) if nbs else "Neighbour labels compared with the given label (backbone A)."
    return [
        ViewEvidence(view="v1", title="Self-confidence (V1)", score=r.get("score_v1"), percentile=r.get("u_v1"),
                     explanation=(f"An out-of-fold classifier gives '{given}' a probability of {p:.2f}." if p is not None
                                  else "How unsure an out-of-fold classifier is about the given label.")),
        ViewEvidence(view="v2", title="Neighbour disagreement (V2, backbone A)", score=r.get("score_v2"), percentile=r.get("u_v2"),
                     explanation=v2_text),
        ViewEvidence(view="v2_B", title="Neighbour disagreement (V2, backbone B)", score=r.get("score_v2_B"), percentile=r.get("u_v2_B"),
                     explanation="The same neighbour check with the second embedding model."),
        ViewEvidence(view="v3", title="Cross-model probe (V3)", score=r.get("score_v3"), percentile=r.get("u_v3"),
                     explanation="Whether a classifier on the other embedding model also doubts the given label."),
    ]


def _why(ctx: RunContext, r: Dict[str, Any], nbs: List[Neighbour], hyg: List[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    if not r.get("scored"):
        out.append(BUCKET_REASON.get(r["route_bucket"], "This row was not scored."))
        return out
    n_scored = int(ctx.run.get("n_scored", 0))
    if r.get("u_rrf") is not None:
        out.append(f"Overall suspicion percentile {_pct(r['u_rrf'])} (rank {r.get('fused_rank')} of {n_scored:,} scored rows; "
                   "1.00 = most likely mislabelled).")
    views = {"V1 self-confidence": r.get("u_v1"), "V2 neighbours": r.get("u_v2"), "V3 cross-model probe": r.get("u_v3")}
    high = [k for k, v in views.items() if v is not None and v >= 0.9]
    if high:
        out.append("Strong signals: " + ", ".join(high) + " (percentile 0.90 or more).")
    disagree = [n for n in nbs if n.label_name != r["given_label_name"]]
    if nbs:
        out.append(f"{len(disagree)} of {len(nbs)} nearest neighbours carry a different label than '{r['given_label_name']}'.")
    if r.get("suggested_label_name") and r.get("suggested_label_name") != r["given_label_name"]:
        src = "LLM judge" if r.get("suggestion_source") == "llm" else "the out-of-fold probe"
        conf = r.get("suggestion_confidence")
        out.append(f"Suggested label: '{r['suggested_label_name']}' from {src}" + (f" (confidence {conf:.2f})." if conf is not None else "."))
    out.append(BUCKET_REASON.get(r["route_bucket"], ""))
    if r.get("llm_source") == "mock":
        out.append("The LLM rationale is from the mock client: Mock LLM (placeholder), not a real judgement.")
    for h in hyg[:3]:
        out.append(f"Hygiene: {h['issue'].replace('_', ' ')} with sample {h['other_sample_id']} (similarity {h['similarity']:.3f}).")
    return [o for o in out if o]


@router.get("/samples/{sample_id}", response_model=Sample)
def sample(ds: str, sample_id: int, request: Request) -> Sample:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    match = s[s["sample_id"] == sample_id]
    if match.empty:
        raise HTTPException(404, f"Sample {sample_id} is not in this audit.")
    r = records(match)[0]
    nbs = _neighbours(ctx, sample_id)
    hyg = []
    h = ctx.hygiene
    if h is not None and not h.empty:
        rel = h[(h["sample_id_i"] == sample_id) | (h["sample_id_j"] == sample_id)]
        for x in records(rel):
            other_side = "j" if int(x["sample_id_i"]) == sample_id else "i"
            hyg.append({"issue": x["issue"], "other_sample_id": x[f"sample_id_{other_side}"], "similarity": x["similarity"],
                        "other_split": x[f"split_{other_side}"], "other_label_name": x.get(f"label_name_{other_side}"),
                        "other_text": x.get(f"text_{other_side}"), "detection": x.get("detection")})
    history = [_record(ctx, d) .model_dump() for d in ctx.decisions if int(d["sample_id"]) == sample_id]
    out = {
        **{k: r.get(k) for k in ("sample_id", "source_row", "text", "split", "scored", "given_label", "given_label_name",
                                 "suggested_label", "suggestion_source", "suggestion_confidence", "p_given_label",
                                 "llm_suggested_label", "llm_confidence", "llm_source", "route_bucket", "fused_score", "fused_rank",
                                 "u_rrf", "decision_status", "final_label")},
        "source_id": None if r.get("source_id") is None else str(r.get("source_id")),
        "suggested_label_name": r.get("suggested_label_name") or None,
        "llm_suggested_label_name": _name(ctx, r.get("llm_suggested_label")),
        "llm_rationale": r.get("llm_rationale") or None,
        "llm_origin": r.get("llm_origin") or None, "llm_answered_at": r.get("llm_answered_at") or None,
        "llm_model_id": (ctx.run.get("llm_judge") or {}).get("model_id") if r.get("llm_origin") else None,
        "final_label_name": _name(ctx, r.get("final_label")),
        "views": _evidence(r, nbs), "why_flagged": _why(ctx, r, nbs, hyg), "neighbours": nbs, "hygiene": json_safe(hyg),
        "history": history,
    }
    if shows_truth(request, ctx):
        out.update(true_label=r.get("true_label"), true_label_name=r.get("true_label_name"), is_noisy=r.get("is_noisy"))
    return Sample(**out)


@router.get("/embedding-map", response_model=EmbeddingMap)
def embedding_map(ds: str, request: Request, max_points: int = Query(20000, ge=100, le=50000)) -> EmbeddingMap:
    ctx = get_ctx(request, ds)
    s = ctx.require_audit()
    if ctx.coords is None or ctx.coords.empty:
        raise HTTPException(409, "This audit has no map coordinates.")
    m = ctx.coords.merge(s, on="sample_id", how="inner")
    m = Filters.from_request(request).apply(m)
    total = int(len(m))
    flagged = m["route_bucket"].isin(MAP_FLAGGED).to_numpy()
    sample_df = stratified_sample(m, max_points, flagged, by="given_label_name")
    truth = shows_truth(request, ctx)
    pts = []
    for r in records(sample_df):
        p = {"sample_id": r["sample_id"], "x": r["x"], "y": r["y"], "label": r["given_label"], "label_name": r["given_label_name"],
             "route_bucket": r["route_bucket"], "fused_score": r.get("fused_score"), "flagged": r["route_bucket"] in MAP_FLAGGED,
             "decision_status": r["decision_status"]}
        if truth:
            p["is_noisy"] = r.get("is_noisy")
        pts.append(MapPoint(**p))
    return EmbeddingMap(method=ctx.run.get("coords_method"), class_names=ctx.class_names, points=pts, total=total, returned=len(pts),
                        sampled=len(pts) < total)


def _record(ctx: RunContext, d: Dict[str, Any]) -> DecisionRecord:
    return DecisionRecord(
        decision_id=int(d["decision_id"]), sample_id=int(d["sample_id"]), source_id=ctx.source_ids.get(int(d["sample_id"])),
        decision=d["decision"],
        original_label=int(d["original_label"]), original_label_name=_name(ctx, d["original_label"]),
        suggested_label=d.get("suggested_label"), suggestion_source=d.get("suggestion_source"), final_label=d.get("final_label"),
        final_label_name=_name(ctx, d.get("final_label")), reviewer=d.get("reviewer"), note=d.get("note"), created_at=str(d["created_at"]),
    )


@router.post("/decisions", response_model=DecisionRecord)
def add_decision(ds: str, body: DecisionIn, request: Request) -> DecisionRecord:
    ctx = get_ctx(request, ds)
    ctx.require_audit()
    final = body.final_label
    if final is None and body.final_label_name is not None:
        if body.final_label_name not in ctx.class_names:
            raise HTTPException(422, f"Unknown class {body.final_label_name!r}.")
        final = ctx.class_names.index(body.final_label_name)
    if body.decision == "custom_label" and final is None:
        raise HTTPException(422, "Choose the label to use.")
    try:
        did = service.record_decision(ctx.path, body.sample_id, body.decision, final_label=final if body.decision == "custom_label" else None,
                                      reviewer=(body.reviewer or None), note=(body.note or None),
                                      request_id=body.request_id or None)
    except service.AuditError as exc:
        raise HTTPException(422, str(exc))
    request.app.state.contexts.invalidate(ds)
    rec = next(d for d in service.list_decisions(ctx.path) if int(d["decision_id"]) == did)
    return _record(ctx, rec)


@router.get("/decisions", response_model=DecisionPage)
def decisions(ds: str, request: Request, decision: str = "", reviewer: str = "", sample_id: Optional[int] = None, page: int = 1,
              page_size: int = Query(50, le=500), sort: Optional[str] = None, order: str = "desc") -> DecisionPage:
    ctx = get_ctx(request, ds)
    ctx.require_audit()
    df = pd.DataFrame(ctx.decisions, columns=["decision_id", "sample_id", "decision", "original_label", "suggested_label",
                                              "suggestion_source", "final_label", "reviewer", "note", "created_at"])
    summary: Dict[str, Any] = {
        "total": int(len(df)),
        "by_decision": {str(k): int(v) for k, v in df["decision"].value_counts().items()},
        "reviewers": sorted({str(r) for r in df["reviewer"].dropna()}),
    }
    s = ctx.scores
    summary["labels_changed"] = int((s["decision_status"] == "changed").sum())
    latest = s[s["decision_status"] != "unreviewed"]
    summary["samples_decided"] = int(len(latest))
    llm_latest = latest[latest["decision"] == "accept_suggestion"]
    summary["accepted_suggestions"] = int(len(llm_latest))
    summary["accepted_llm_suggestions"] = int((llm_latest["suggestion_source"] == "llm").sum())
    if decision:
        df = df[df["decision"].isin(decision.split(","))]
    if reviewer:
        df = df[df["reviewer"] == reviewer]
    if sample_id is not None:
        df = df[df["sample_id"] == sample_id]
    page_df, total = paginate(df, page=page, page_size=page_size, sort=sort, order=order,
                              allowed_sort=["decision_id", "sample_id", "decision", "reviewer"], default_sort="decision_id")
    return DecisionPage(items=[_record(ctx, d) for d in records(page_df)], total=total, page=page, page_size=page_size, summary=summary)
