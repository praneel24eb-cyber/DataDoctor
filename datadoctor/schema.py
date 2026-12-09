from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any, Literal, Tuple
import numpy as np
import pandas as pd


@dataclass
class KNNIndexData:
    indices: np.ndarray      # Shape: (N_train, k_max), dtype: int32 (-1 if invalid; excludes self & SHA-1 exact dups)
    similarities: np.ndarray # Shape: (N_train, k_max), dtype: float32 (cosine similarity in [-1, 1])
    valid: Optional[np.ndarray] = None  # Shape: (N_train, k_max), dtype: bool

    def __post_init__(self) -> None:
        if self.valid is None:
            self.valid = np.asarray(self.indices) >= 0


@dataclass
class HygieneReport:
    exact_duplicate_groups: List[List[int]] = field(default_factory=list)
    near_duplicate_pairs: List[Tuple[int, int, float]] = field(default_factory=list)
    cross_split_leakage_pairs: List[Tuple[int, int, str]] = field(default_factory=list)
    label_conflict_pairs: List[Tuple[int, int]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    issue_records: Optional[List[Dict[str, Any]]] = None

    _DATAFRAME_COLUMNS = [
        "issue",
        "group_id",
        "i",
        "j",
        "sample_id_i",
        "sample_id_j",
        "split_i",
        "split_j",
        "label_i",
        "label_j",
        "similarity",
        "detection",
    ]

    def to_dataframe(self) -> pd.DataFrame:
        """Return one row per (pair, issue) with full sample/split/label context."""
        if self.issue_records is not None:
            return pd.DataFrame(self.issue_records, columns=self._DATAFRAME_COLUMNS)

        rows: List[Dict[str, Any]] = []
        exact_pair_set = set()
        for gid, grp in enumerate(self.exact_duplicate_groups):
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    i, j = min(grp[a], grp[b]), max(grp[a], grp[b])
                    exact_pair_set.add((i, j))
                    rows.append(
                        {
                            "issue": "exact_dup",
                            "group_id": gid,
                            "i": i,
                            "j": j,
                            "sample_id_i": i,
                            "sample_id_j": j,
                            "split_i": "",
                            "split_j": "",
                            "label_i": -1,
                            "label_j": -1,
                            "similarity": 1.0,
                            "detection": "sha1",
                        }
                    )
        near_sim = {(min(i, j), max(i, j)): float(s) for i, j, s in self.near_duplicate_pairs}
        for (i, j), sim in sorted(near_sim.items()):
            rows.append(
                {
                    "issue": "near_dup",
                    "group_id": -1,
                    "i": i,
                    "j": j,
                    "sample_id_i": i,
                    "sample_id_j": j,
                    "split_i": "",
                    "split_j": "",
                    "label_i": -1,
                    "label_j": -1,
                    "similarity": sim,
                    "detection": "mutual_knn",
                }
            )
        for i, j, kind in self.cross_split_leakage_pairs:
            pair = (min(i, j), max(i, j))
            is_exact = kind == "exact_sha1" or pair in exact_pair_set
            rows.append(
                {
                    "issue": "cross_split_leak",
                    "group_id": -1,
                    "i": pair[0],
                    "j": pair[1],
                    "sample_id_i": pair[0],
                    "sample_id_j": pair[1],
                    "split_i": "",
                    "split_j": "",
                    "label_i": -1,
                    "label_j": -1,
                    "similarity": 1.0 if is_exact else near_sim.get(pair, 0.0),
                    "detection": "sha1" if is_exact else "mutual_knn",
                }
            )
        for i, j in self.label_conflict_pairs:
            pair = (min(i, j), max(i, j))
            is_exact = pair in exact_pair_set
            rows.append(
                {
                    "issue": "label_conflict",
                    "group_id": -1,
                    "i": pair[0],
                    "j": pair[1],
                    "sample_id_i": pair[0],
                    "sample_id_j": pair[1],
                    "split_i": "",
                    "split_j": "",
                    "label_i": -1,
                    "label_j": -1,
                    "similarity": 1.0 if is_exact else near_sim.get(pair, 0.0),
                    "detection": "sha1" if is_exact else "mutual_knn",
                }
            )
        return pd.DataFrame(rows, columns=self._DATAFRAME_COLUMNS)


@dataclass
class DatasetArtifact:
    dataset_name: str
    modality: Literal["vision", "text"]
    sample_ids: np.ndarray                     # Shape: (N_total,), dtype: int64
    split: np.ndarray                          # Shape: (N_total,), values in {"train", "test"}
    raw_references: List[str]                  # Length: N_total (filepaths or raw text strings)
    sha1_hashes: np.ndarray                    # Shape: (N_total,), dtype: "<U40" (exact content hash)
    class_names: List[str]                     # Length: C
    
    # Labels: Shape (N_total,), dtype: int64, values in 0..C-1
    # Note: For i where split[i] == "test", given_labels[i] == true_labels[i] always.
    given_labels: np.ndarray                   # Observed/corrupted labels \tilde{y} on train
    true_labels: Optional[np.ndarray] = None   # Latent clean labels y (benchmark mode only)
    is_noisy: Optional[np.ndarray] = None      # Shape: (N_train,), bool: given_labels[train] != true_labels[train]
    
    # Per-Backbone Cached Representations (Keys: "A", "B", "C")
    # Embeddings shape: (N_total, D), float32, strictly L2-normalized upon load
    embeddings: Dict[str, np.ndarray] = field(default_factory=dict)
    # OOF Probs shape: (N_train, C), float32 (computed strictly on train split)
    oof_probs: Dict[str, np.ndarray] = field(default_factory=dict)
    knn_cache: Dict[str, KNNIndexData] = field(default_factory=dict)
    
    # Training-Split Suspicion Scores, Ranks & Percentiles — Shape: (N_train,)
    # Higher score = MORE suspicious; Rank 1 = MOST suspicious; Percentile u = 1.0 = MOST suspicious
    view_scores: Dict[str, np.ndarray] = field(default_factory=dict)      # Keys: "v1", "v2", "v3", "v2_B"
    view_ranks: Dict[str, np.ndarray] = field(default_factory=dict)       # 1-indexed average ranks in [1, N_train]
    view_percentiles: Dict[str, np.ndarray] = field(default_factory=dict) # u_m in [0, 1]
    
    baseline_scores: Dict[str, np.ndarray] = field(default_factory=dict)  # Keys: "loss_self_conf", "cleanlab_cl", "deep_knn", "simifeat_r", "random"
    fused_score: Optional[np.ndarray] = None   # Shape: (N_train,), float64
    fused_rank: Optional[np.ndarray] = None    # Shape: (N_train,), int64 (strictly 1..N_train permutation)
    u_rrf: Optional[np.ndarray] = None         # Shape: (N_train,), float64 in [0, 1]: (N_train - fused_rank) / (N_train - 1)
    
    # Routing & LLM Judge Outputs — Shape: (N_train,)
    estimated_noise_rate: float = 0.10         # Estimated from Confident Joint trace
    route_bucket: Optional[np.ndarray] = None  # Values in {"auto_flag", "llm_judge", "human_queue", "auto_clear"}
    llm_suggested_label: Optional[np.ndarray] = None  # Shape: (N_train,), int64 (-1 if not called)
    llm_confidence: Optional[np.ndarray] = None       # Shape: (N_train,), float32
    llm_rationale: Optional[List[str]] = None         # Length: N_train ("" if not called)
    
    # Metadata (dataset_hash, seed, transition matrices, timings, versions)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def train_mask(self) -> np.ndarray:
        return self.split == "train"

    @property
    def test_mask(self) -> np.ndarray:
        return self.split == "test"

    @property
    def n_train(self) -> int:
        return int(np.sum(self.train_mask))

    @property
    def n_test(self) -> int:
        return int(np.sum(self.test_mask))

    def validate(self, stage: Literal["loaded", "scored", "routed"] = "loaded") -> None:
        """Assert structural, split-isolation, label-range, and stage invariants."""
        if stage not in {"loaded", "scored", "routed"}:
            raise ValueError(f"Unknown validation stage: {stage!r}")
        if self.modality not in {"vision", "text"}:
            raise ValueError(f"Unsupported modality: {self.modality!r}")

        sample_ids = np.asarray(self.sample_ids)
        if sample_ids.ndim != 1:
            raise ValueError("sample_ids must be 1-dimensional.")
        n_total = sample_ids.size
        if len(np.unique(sample_ids)) != n_total:
            raise ValueError("sample_ids must be unique.")

        split = np.asarray(self.split)
        if split.shape != (n_total,):
            raise ValueError(f"split must have length {n_total}, got {split.shape}.")
        invalid_splits = set(split.tolist()) - {"train", "test"}
        if invalid_splits:
            raise ValueError(f"Invalid split values: {sorted(invalid_splits)}")

        if len(self.raw_references) != n_total:
            raise ValueError(f"raw_references must have length {n_total}, got {len(self.raw_references)}.")

        sha1 = np.asarray(self.sha1_hashes)
        if sha1.shape != (n_total,):
            raise ValueError(f"sha1_hashes must have length {n_total}, got {sha1.shape}.")

        num_classes = len(self.class_names)
        if num_classes < 1:
            raise ValueError("class_names must contain at least one class.")

        given = np.asarray(self.given_labels)
        if given.shape != (n_total,) or not np.issubdtype(given.dtype, np.integer):
            raise ValueError(f"given_labels must be a 1D integer array of length {n_total}.")
        if n_total > 0 and (np.any(given < 0) or np.any(given >= num_classes)):
            raise ValueError(f"given_labels must lie in [0, {num_classes}).")

        t_mask = self.train_mask
        te_mask = self.test_mask
        n_train = self.n_train

        if self.true_labels is not None:
            true = np.asarray(self.true_labels)
            if true.shape != (n_total,) or not np.issubdtype(true.dtype, np.integer):
                raise ValueError(f"true_labels must be a 1D integer array of length {n_total}.")
            if n_total > 0 and (np.any(true < 0) or np.any(true >= num_classes)):
                raise ValueError(f"true_labels must lie in [0, {num_classes}).")
            if not np.array_equal(given[te_mask], true[te_mask]):
                raise ValueError("Train/test isolation violated: given_labels[test] != true_labels[test].")

        if self.is_noisy is not None:
            noisy = np.asarray(self.is_noisy)
            if noisy.shape != (n_train,) or noisy.dtype != bool:
                raise ValueError(f"is_noisy must be a bool array of shape ({n_train},).")
            if self.true_labels is not None:
                expected_noisy = given[t_mask] != np.asarray(self.true_labels)[t_mask]
                if not np.array_equal(noisy, expected_noisy):
                    raise ValueError("is_noisy does not match given_labels[train] != true_labels[train].")

        for key, emb in self.embeddings.items():
            emb_arr = np.asarray(emb)
            if emb_arr.ndim != 2 or emb_arr.shape[0] != n_total:
                raise ValueError(f"embeddings[{key!r}] must have shape ({n_total}, D), got {emb_arr.shape}.")

        for key, probs in self.oof_probs.items():
            p_arr = np.asarray(probs)
            if p_arr.shape != (n_train, num_classes):
                raise ValueError(f"oof_probs[{key!r}] must have shape ({n_train}, {num_classes}), got {p_arr.shape}.")

        for mapping_name in ("view_scores", "view_ranks", "view_percentiles", "baseline_scores"):
            mapping = getattr(self, mapping_name)
            for key, arr in mapping.items():
                v_arr = np.asarray(arr)
                if v_arr.shape != (n_train,):
                    raise ValueError(f"{mapping_name}[{key!r}] must have length {n_train}, got {v_arr.shape}.")

        for attr in ("fused_score", "fused_rank", "u_rrf"):
            val = getattr(self, attr)
            if val is not None and np.asarray(val).shape != (n_train,):
                raise ValueError(f"{attr} must have length {n_train}, got {np.asarray(val).shape}.")

        if stage in {"scored", "routed"}:
            missing_views = {"v1", "v2", "v3"} - set(self.view_scores.keys())
            if missing_views:
                raise ValueError(f"Scored stage missing view_scores: {sorted(missing_views)}")
            for attr in ("fused_score", "fused_rank", "u_rrf"):
                if getattr(self, attr) is None:
                    raise ValueError(f"Scored stage requires non-None {attr}.")

        if stage == "routed":
            if self.route_bucket is None:
                raise ValueError("Routed stage requires non-None route_bucket.")
            rb = np.asarray(self.route_bucket)
            if rb.shape != (n_train,):
                raise ValueError(f"route_bucket must have length {n_train}, got {rb.shape}.")
            invalid_buckets = set(rb.tolist()) - {"auto_flag", "llm_judge", "human_queue", "auto_clear"}
            if invalid_buckets:
                raise ValueError(f"Invalid route_bucket values: {sorted(invalid_buckets)}")
            if self.llm_suggested_label is not None and np.asarray(self.llm_suggested_label).shape != (n_train,):
                raise ValueError(f"llm_suggested_label must have length {n_train}.")

    def to_scores_dataframe(self) -> pd.DataFrame:
        """Exports the FR-12 compliant `scores.parquet` table for the training split."""
        t_mask = self.train_mask
        data = {
            "sample_id": self.sample_ids[t_mask],
            "sample_sha1": self.sha1_hashes[t_mask],
            "reference": [self.raw_references[i] for i in np.flatnonzero(t_mask)],
            "given_label": self.given_labels[t_mask],
        }
        if self.true_labels is not None:
            data["true_label"] = self.true_labels[t_mask]
        if self.is_noisy is not None:
            data["is_noisy"] = self.is_noisy
        for k, v in self.view_scores.items():
            data[f"score_{k}"] = v
        for k, v in self.view_ranks.items():
            data[f"rank_{k}"] = v
        for k, v in self.view_percentiles.items():
            data[f"u_{k}"] = v
        for k, v in self.baseline_scores.items():
            data[f"baseline_{k}"] = v
        if self.fused_score is not None:
            data["fused_score"] = self.fused_score
        if self.fused_rank is not None:
            data["fused_rank"] = self.fused_rank
        if self.u_rrf is not None:
            data["u_rrf"] = self.u_rrf
        if self.route_bucket is not None:
            data["route_bucket"] = self.route_bucket
        if self.llm_suggested_label is not None:
            data["llm_suggested_label"] = self.llm_suggested_label
        if self.llm_confidence is not None:
            data["llm_confidence"] = self.llm_confidence
        if self.llm_rationale is not None:
            data["llm_rationale"] = self.llm_rationale
        judge_meta = self.meta.get("llm_judge", {})
        if "reference_pool_degraded" in judge_meta:
            data["reference_pool_degraded"] = bool(judge_meta["reference_pool_degraded"])
        return pd.DataFrame(data)

