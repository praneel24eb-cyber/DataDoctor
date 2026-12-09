from collections import defaultdict
from pathlib import Path
from typing import Optional, Union, Tuple
import warnings
import numpy as np

from datadoctor.schema import DatasetArtifact, KNNIndexData


def build_knn_index(
    embeddings_train: np.ndarray,
    sha1_hashes_train: np.ndarray,
    k_max: int = 50,
    batch_size: int = 2000,
) -> KNNIndexData:
    """Builds and caches the top k_max nearest neighbours on training embeddings.
    
    CRITICAL INVARIANT: Exact-Duplicate Exclusion Rule.
    When building the neighbour list for training sample i, exclude index j if:
    j == i OR sha1_hashes[i] == sha1_hashes[j].
    (Never rely on a cosine threshold to filter exact duplicates).
    Never pads missing slots by repeating neighbours; invalid slots use index -1 and valid=False.
    """
    n_samples = len(embeddings_train)
    actual_k = min(k_max, max(0, n_samples - 1))

    if actual_k == 0:
        return KNNIndexData(
            indices=np.empty((n_samples, 0), dtype=np.int32),
            similarities=np.empty((n_samples, 0), dtype=np.float32),
            valid=np.empty((n_samples, 0), dtype=bool),
        )

    indices_out = np.full((n_samples, actual_k), -1, dtype=np.int32)
    sims_out = np.zeros((n_samples, actual_k), dtype=np.float32)
    valid_out = np.zeros((n_samples, actual_k), dtype=bool)

    hash_to_indices = defaultdict(list)
    for idx, h in enumerate(sha1_hashes_train):
        hash_to_indices[str(h)].append(idx)

    # Fast chunked dot product
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        chunk = embeddings_train[start:end]
        sims_chunk = np.dot(chunk, embeddings_train.T)  # Shape: (B, N)

        for local_idx in range(end - start):
            global_idx = start + local_idx
            i_hash = str(sha1_hashes_train[global_idx])
            sims_i = sims_chunk[local_idx].copy()

            # Mask self and every exact SHA-1 duplicate BEFORE top-k selection
            same_hash_idx = hash_to_indices[i_hash]
            sims_i[same_hash_idx] = -np.inf
            sims_i[global_idx] = -np.inf

            finite_count = int(np.sum(np.isfinite(sims_i)))
            take = min(actual_k, finite_count)
            if take == 0:
                continue

            if take < n_samples:
                cand = np.argpartition(-sims_i, take - 1)[:take]
            else:
                cand = np.arange(n_samples)
            cand = cand[np.isfinite(sims_i[cand])]
            cand = cand[np.argsort(-sims_i[cand], kind="mergesort")[:take]]

            n_valid = len(cand)
            indices_out[global_idx, :n_valid] = cand.astype(np.int32)
            sims_out[global_idx, :n_valid] = sims_i[cand].astype(np.float32)
            valid_out[global_idx, :n_valid] = True

    return KNNIndexData(indices=indices_out, similarities=sims_out, valid=valid_out)


def compute_v2_scores(
    artifact: DatasetArtifact,
    backbone_key: str = "A",
    k: int = 15,
) -> np.ndarray:
    """View 2: Similarity-Weighted k-NN Disagreement on Backbone embeddings.
    
    Formula:
    S_V2(i) = \\frac{\\sum_{j \\in \\mathcal{N}_k(i)} w_{ij} \\mathbb{I}(\\tilde{y}_j \\neq \\tilde{y}_i)}{\\sum_{j \\in \\mathcal{N}_k(i)} w_{ij}}
    where w_{ij} = \\max(s_{ij}, 10^{-6}).
    Samples with zero valid non-duplicate neighbours receive 0.5 (uninformative).
    """
    t_mask = artifact.train_mask
    train_labels = artifact.given_labels[t_mask]
    n_train = artifact.n_train

    if backbone_key not in artifact.knn_cache:
        if backbone_key not in artifact.embeddings:
            raise KeyError(f"Embeddings for backbone {backbone_key} not found in artifact.")
        emb_train = artifact.embeddings[backbone_key][t_mask]
        hashes_train = artifact.sha1_hashes[t_mask]
        artifact.knn_cache[backbone_key] = build_knn_index(emb_train, hashes_train, k_max=max(k, 50))

    knn_data = artifact.knn_cache[backbone_key]
    k_eff = min(k, knn_data.indices.shape[1])
    if k_eff == 0:
        warnings.warn(f"No valid k-NN neighbours available for backbone {backbone_key!r}; returning 0.5.", RuntimeWarning)
        return np.full(n_train, 0.5, dtype=np.float32)

    indices = knn_data.indices[:, :k_eff]
    sims = knn_data.similarities[:, :k_eff]
    valid = (knn_data.valid[:, :k_eff] if knn_data.valid is not None else (indices >= 0)) & (indices >= 0)

    safe_idx = np.where(valid, indices, 0)
    weights = np.where(valid, np.maximum(sims, 1e-6), 0.0)

    neighbor_labels = train_labels[safe_idx]
    disagreements = (neighbor_labels != train_labels[:, np.newaxis]).astype(np.float32) * valid

    denom = np.sum(weights, axis=1)
    has_valid = denom > 0.0
    if not np.all(has_valid):
        n_empty = int(np.sum(~has_valid))
        warnings.warn(f"{n_empty} sample(s) had 0 valid non-duplicate k-NN neighbours; assigning score 0.5.", RuntimeWarning)

    v2_scores = np.full(n_train, 0.5, dtype=np.float32)
    v2_scores[has_valid] = (np.sum(weights[has_valid] * disagreements[has_valid], axis=1) / denom[has_valid]).astype(np.float32)
    return v2_scores

