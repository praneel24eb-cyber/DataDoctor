"""Data Hygiene: summary cards, per-split breakdown, issue table and duplicate groups."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from datadoctor.api.core import paginate, records
from datadoctor.api.models import HygieneGroup, HygieneIssue, HygieneSummary, Page
from datadoctor.api.routers import get_ctx

router = APIRouter(prefix="/api/{ds}/hygiene", tags=["hygiene"])

ISSUES = ("exact_dup", "near_dup", "cross_split_leak", "label_conflict")
ISSUE_COLUMNS = list(HygieneIssue.model_fields)


def _frame(ctx) -> pd.DataFrame:
    h = ctx.hygiene
    if h is None or h.empty:
        return pd.DataFrame(columns=ISSUE_COLUMNS)
    h = h.copy()
    for col in ("label_name_i", "label_name_j"):
        if col not in h:
            h[col] = None
    for col in ("text_i", "text_j", "detection", "split_i", "split_j"):
        h[col] = h[col].fillna("").astype(str)
    for side in ("i", "j"):
        h[f"source_id_{side}"] = pd.Series([ctx.source_ids.get(int(v)) for v in h[f"sample_id_{side}"]], index=h.index, dtype=object)
    return h


@router.get("/summary", response_model=HygieneSummary)
def hygiene_summary(ds: str, request: Request) -> HygieneSummary:
    ctx = get_ctx(request, ds)
    h = _frame(ctx)
    counts = {k: int((h["issue"] == k).sum()) for k in ISSUES if k != "label_conflict" or ctx.is_audit}
    per_split = []
    for split in ("train", "test"):
        for issue in counts:
            sub = h[h["issue"] == issue]
            n = int(((sub["split_i"] == split) | (sub["split_j"] == split)).sum())
            per_split.append({"split": split, "issue": issue, "pairs": n})
    affected = set(h["sample_id_i"].astype(int)) | set(h["sample_id_j"].astype(int)) if len(h) else set()
    groups = h.loc[(h["issue"] == "exact_dup") & (h["group_id"] >= 0), "group_id"].nunique() if len(h) else 0
    return HygieneSummary(counts=counts, samples_affected=len(affected), per_split=per_split, n_exact_groups=int(groups),
                          labelled=ctx.is_audit)


@router.get("/issues", response_model=Page[HygieneIssue])
def hygiene_issues(
    ds: str,
    request: Request,
    issue: str = "",
    split: str = "",
    sample_id: int | None = None,
    page: int = 1,
    page_size: int = Query(50, le=500),
    sort: str | None = None,
    order: str = "desc",
) -> Page[HygieneIssue]:
    ctx = get_ctx(request, ds)
    h = _frame(ctx)
    if issue:
        wanted = [v for v in issue.split(",") if v]
        unknown = set(wanted) - set(ISSUES)
        if unknown:
            raise HTTPException(422, f"Unknown issue type(s) {sorted(unknown)}; use {list(ISSUES)}.")
        h = h[h["issue"].isin(wanted)]
    if split:
        h = h[(h["split_i"] == split) | (h["split_j"] == split)]
    if sample_id is not None:
        h = h[(h["sample_id_i"] == sample_id) | (h["sample_id_j"] == sample_id)]
    page_df, total = paginate(h, page=page, page_size=page_size, sort=sort, order=order,
                              allowed_sort=["similarity", "issue", "sample_id_i", "sample_id_j", "group_id"], default_sort="similarity")
    return Page[HygieneIssue](items=[HygieneIssue(**r) for r in records(page_df[ISSUE_COLUMNS])], total=total, page=page, page_size=page_size)


@router.get("/groups/{group_id}", response_model=HygieneGroup)
def hygiene_group(ds: str, group_id: int, request: Request) -> HygieneGroup:
    ctx = get_ctx(request, ds)
    h = _frame(ctx)
    sub = h[(h["issue"] == "exact_dup") & (h["group_id"] == group_id)]
    if sub.empty:
        raise HTTPException(404, f"No exact-duplicate group {group_id}.")
    members = {}
    for side in ("i", "j"):
        for _, r in sub.iterrows():
            sid = int(r[f"sample_id_{side}"])
            members[sid] = {"sample_id": sid, "source_id": ctx.source_ids.get(sid), "split": r[f"split_{side}"], "label_name": r.get(f"label_name_{side}"),
                            "text": r[f"text_{side}"]}
    if ctx.is_audit:
        s = ctx.scores.set_index("sample_id")
        for sid, m in members.items():
            if sid in s.index:
                m["route_bucket"] = str(s.at[sid, "route_bucket"])
                m["decision_status"] = str(s.at[sid, "decision_status"])
    return HygieneGroup(group_id=group_id, members=[members[k] for k in sorted(members)])
