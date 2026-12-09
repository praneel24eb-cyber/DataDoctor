from collections import defaultdict
from dataclasses import dataclass
import os
from typing import List, Tuple, Dict, Any, Set, Optional
import numpy as np
import torch
import pandas as pd

from datadoctor.schema import DatasetArtifact, HygieneReport


@dataclass
class NearDupCalibration:
    """Result of calibrating the near-duplicate cosine similarity threshold."""

    threshold: float
    f1: float
    precision: float
    recall: float
    table: pd.DataFrame


def _mutual_knn_candidates(
    embeddings: np.ndarray,
    sha1_hashes: Optional[np.ndarray] = None,
    k: int = 15,
    mutual: bool = True,
    batch_size: int = 1000,
) -> Dict[Tuple[int, int], float]:
    """Return candidate pairs {(i, j): cosine_sim} with i < j excluding self and exact SHA-1 duplicates."""
    emb = np.asarray(embeddings, dtype=np.float32)
    n_total = emb.shape[0]
    k_eff = min(int(k), n_total - 1)
    if n_total < 2 or k_eff < 1:
        return {}

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)

    hashes_str: Optional[List[str]] = None
    if sha1_hashes is not None:
        hashes_str = [str(h) for h in sha1_hashes]

    neighbor_maps: List[Dict[int, float]] = [{} for _ in range(n_total)]

    device = torch.device(os.getenv("DATA_DOCTOR_KNN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    emb_tensor = torch.as_tensor(emb, dtype=torch.float32, device=device)
    hashes_array = np.asarray(hashes_str) if hashes_str is not None else None
    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        with torch.no_grad():
            sims_chunk = emb_tensor[start:end] @ emb_tensor.T
            sims_chunk[torch.arange(end - start, device=device), torch.arange(start, end, device=device)] = -torch.inf
            if hashes_array is not None:
                for local_idx, global_idx in enumerate(range(start, end)):
                    dup_indices = np.flatnonzero(hashes_array == hashes_array[global_idx])
                    sims_chunk[local_idx, torch.as_tensor(dup_indices, device=device)] = -torch.inf
            top_vals, top_indices = torch.topk(sims_chunk, k=k_eff, dim=1, largest=True, sorted=True)
            top_vals, top_indices = top_vals.cpu().numpy(), top_indices.cpu().numpy()

        for l_idx in range(end - start):
            g_idx = start + l_idx
            cand, sims_i = top_indices[l_idx], top_vals[l_idx]
            valid = np.isfinite(sims_i) & (cand != g_idx)
            cand, sims_i = cand[valid], sims_i[valid]
            order = np.argsort(-sims_i, kind="mergesort")
            cand, sims_i = cand[order], sims_i[order]

            neighbor_maps[g_idx] = {int(j): float(sim) for j, sim in zip(cand, sims_i)}

    candidates: Dict[Tuple[int, int], float] = {}
    for i in range(n_total):
        nbrs_i = neighbor_maps[i]
        for j, sim_ij in nbrs_i.items():
            if mutual and i not in neighbor_maps[j]:
                continue
            pair = (i, j) if i < j else (j, i)
            if pair not in candidates:
                candidates[pair] = sim_ij
    return candidates


def calibrate_neardup_threshold(
    embeddings: np.ndarray,
    ground_truth_pairs: Set[Tuple[int, int]],
    sha1_hashes: Optional[np.ndarray] = None,
    k: int = 15,
    mutual: bool = True,
    threshold_candidates: Optional[np.ndarray] = None,
) -> NearDupCalibration:
    """Calibrate tau_dup by maximizing F1 on candidate pairs generated with _mutual_knn_candidates."""
    if threshold_candidates is None:
        threshold_candidates = np.linspace(0.85, 0.995, 30)

    gt_normalized = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in ground_truth_pairs
        if int(a) != int(b)
    }
    candidates = _mutual_knn_candidates(embeddings, sha1_hashes=sha1_hashes, k=k, mutual=mutual)

    rows: List[Dict[str, Any]] = []
    best_f1 = -1.0
    best_prec = 0.0
    best_rec = 0.0
    best_thresh = 0.965

    for raw_thresh in threshold_candidates:
        thresh = float(raw_thresh)
        predicted = {pair for pair, sim in candidates.items() if sim >= thresh}
        tp = len(predicted & gt_normalized)
        fp = len(predicted - gt_normalized)
        fn = len(gt_normalized - predicted)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        rows.append(
            {
                "threshold": thresh,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )

        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and thresh > best_thresh):
            best_f1 = float(f1)
            best_prec = float(precision)
            best_rec = float(recall)
            best_thresh = thresh

    table = pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1"])
    return NearDupCalibration(
        threshold=best_thresh,
        f1=max(0.0, best_f1),
        precision=best_prec,
        recall=best_rec,
        table=table,
    )


def scan_dataset_hygiene(
    artifact: DatasetArtifact,
    tau_dup: float = 0.965,
    k_mutual: int = 15,
    backbone_key: str = "A",
) -> HygieneReport:
    """Three-Pass Dataset Hygiene Scanner operating over the entire dataset (train + test).
    
    Pass 1: Exact Duplicates via SHA-1 hashing (zero cosine drift).
    Pass 2: Near-Duplicates via Mutual k-NN graph on Backbone A embeddings with cosine sim >= tau_dup.
    Pass 3: Non-exclusive Cross-Split Train/Test Leakage and Label Conflicts.
    """
    n_total = len(artifact.sample_ids)
    sample_ids = artifact.sample_ids
    splits = artifact.split
    labels = artifact.given_labels
    hashes = artifact.sha1_hashes

    issue_records: List[Dict[str, Any]] = []
    affected_samples: Set[int] = set()

    def _record(
        issue: str,
        group_id: int,
        i: int,
        j: int,
        similarity: float,
        detection: str,
    ) -> None:
        affected_samples.add(i)
        affected_samples.add(j)
        issue_records.append(
            {
                "issue": issue,
                "group_id": int(group_id),
                "i": int(i),
                "j": int(j),
                "sample_id_i": int(sample_ids[i]),
                "sample_id_j": int(sample_ids[j]),
                "split_i": str(splits[i]),
                "split_j": str(splits[j]),
                "label_i": int(labels[i]),
                "label_j": int(labels[j]),
                "similarity": float(similarity),
                "detection": detection,
            }
        )

    # --- PASS 1: Exact Duplicates via SHA-1 ---
    hash_groups = defaultdict(list)
    for idx, h in enumerate(hashes):
        hash_groups[str(h)].append(idx)

    exact_dup_groups = [group for group in hash_groups.values() if len(group) > 1]
    exact_dup_pairs: Set[Tuple[int, int]] = set()
    for gid, grp in enumerate(exact_dup_groups):
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                pair = (min(grp[a], grp[b]), max(grp[a], grp[b]))
                if pair not in exact_dup_pairs:
                    exact_dup_pairs.add(pair)
                    _record("exact_dup", gid, pair[0], pair[1], 1.0, "sha1")

    # --- PASS 2: Near-Duplicates via Mutual k-NN on Backbone A ---
    near_dup_pairs: List[Tuple[int, int, float]] = []
    if backbone_key in artifact.embeddings and n_total >= 2:
        candidates = _mutual_knn_candidates(
            artifact.embeddings[backbone_key],
            sha1_hashes=hashes,
            k=k_mutual,
            mutual=True,
        )
        for pair, sim_ij in sorted(candidates.items()):
            if sim_ij >= tau_dup and pair not in exact_dup_pairs:
                near_dup_pairs.append((pair[0], pair[1], float(sim_ij)))
                _record("near_dup", -1, pair[0], pair[1], float(sim_ij), "mutual_knn")

    # --- PASS 3: Non-exclusive Cross-Split Leakage & Label Conflicts ---
    cross_split_leakage: List[Tuple[int, int, str]] = []
    label_conflicts: List[Tuple[int, int]] = []

    for i, j in sorted(exact_dup_pairs):
        if splits[i] != splits[j]:
            cross_split_leakage.append((i, j, "exact_sha1"))
            _record("cross_split_leak", -1, i, j, 1.0, "sha1")
        if labels[i] != labels[j]:
            label_conflicts.append((i, j))
            _record("label_conflict", -1, i, j, 1.0, "sha1")

    for i, j, sim in near_dup_pairs:
        if splits[i] != splits[j]:
            cross_split_leakage.append((i, j, f"near_dup_{sim:.4f}"))
            _record("cross_split_leak", -1, i, j, float(sim), "mutual_knn")
        if labels[i] != labels[j]:
            label_conflicts.append((i, j))
            _record("label_conflict", -1, i, j, float(sim), "mutual_knn")

    per_split: Dict[str, Any] = {}
    for split_name in ("train", "test"):
        split_affected = {idx for idx in affected_samples if str(splits[idx]) == split_name}
        split_issues = defaultdict(int)
        for rec in issue_records:
            if rec["split_i"] == split_name or rec["split_j"] == split_name:
                split_issues[rec["issue"]] += 1
        per_split[split_name] = {
            "n_samples_affected": len(split_affected),
            **dict(split_issues),
        }

    summary = {
        "n_exact_duplicate_groups": len(exact_dup_groups),
        "n_exact_duplicate_pairs": len(exact_dup_pairs),
        "n_near_duplicate_pairs": len(near_dup_pairs),
        "n_cross_split_leakage_pairs": len(cross_split_leakage),
        "n_label_conflict_pairs": len(label_conflicts),
        "n_samples_affected": len(affected_samples),
        "per_split": per_split,
        "tau_dup": tau_dup,
        "k_mutual": k_mutual,
    }

    return HygieneReport(
        exact_duplicate_groups=exact_dup_groups,
        near_duplicate_pairs=near_dup_pairs,
        cross_split_leakage_pairs=cross_split_leakage,
        label_conflict_pairs=label_conflicts,
        summary=summary,
        issue_records=issue_records,
    )
