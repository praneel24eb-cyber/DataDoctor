"""Fill the LLM budget with the most suspicious review-queue rows (product option; the research router is untouched).

The research router only sends rows to the LLM judge when the detection views disagree, so on a file where they rarely
disagree the budget goes unused. This option takes ``human_queue`` rows by fused score, highest first, and moves them to
``llm_judge`` until the budget is used. It runs after ``assign_route_buckets`` and never touches ``auto_flag`` or
``auto_clear`` rows.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from datadoctor.schema import DatasetArtifact


def llm_budget(budget_cap_fraction: float, n_scored: int) -> int:
    """``ceil(cap * n_scored)``: the number of rows the LLM may see."""
    return int(math.ceil(float(budget_cap_fraction) * int(n_scored) - 1e-9))


def fill_llm_budget(artifact: DatasetArtifact, budget_cap_fraction: float) -> Dict[str, Any]:
    """Move the highest-fused-score human_queue rows to llm_judge, up to the budget. Returns what was done."""
    buckets = np.asarray(artifact.route_bucket).copy()
    fused = np.asarray(artifact.fused_score, dtype=np.float64)
    n = int(buckets.shape[0])
    budget = llm_budget(budget_cap_fraction, n)
    already = int((buckets == "llm_judge").sum())
    queue = np.flatnonzero(buckets == "human_queue")
    room = max(0, budget - already)
    take = int(min(room, queue.size))
    if take:
        order = queue[np.argsort(-fused[queue], kind="mergesort")]  # stable: ties keep row order
        buckets[order[:take]] = "llm_judge"
        artifact.route_bucket = buckets
    info = {
        "selection": "top_b", "budget": int(budget), "already_routed_by_disagreement": already,
        "moved_from_human_queue": take, "human_queue_available": int(queue.size), "llm_judge_total": already + take,
    }
    artifact.meta.setdefault("router_thresholds", {})["budget_fill"] = info
    return info
