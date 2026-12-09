import warnings
import numpy as np
from datadoctor.schema import DatasetArtifact


def compute_deep_knn_scores(
    artifact: DatasetArtifact,
    backbone_key: str = "A",
    k: int = 15,
) -> np.ndarray:
    """Bahri et al. (ICML 2020) unweighted k-NN label disagreement baseline.
    
    Produces discrete steps in {0/k, 1/k, ..., k/k} over valid neighbours.
    Samples with 0 valid neighbours receive 0.5.
    """
    t_mask = artifact.train_mask
    train_labels = artifact.given_labels[t_mask]
    n_train = artifact.n_train

    knn_data = artifact.knn_cache.get(backbone_key)
    if knn_data is None:
        from datadoctor.detectors.v2_knn import build_knn_index
        emb_train = artifact.embeddings[backbone_key][t_mask]
        hashes_train = artifact.sha1_hashes[t_mask]
        knn_data = build_knn_index(emb_train, hashes_train, k_max=max(k, 50))
        artifact.knn_cache[backbone_key] = knn_data

    k_eff = min(k, knn_data.indices.shape[1])
    if k_eff == 0:
        warnings.warn(f"No valid k-NN neighbours available for deep_knn ({backbone_key!r}); returning 0.5.", RuntimeWarning)
        return np.full(n_train, 0.5, dtype=np.float32)

    indices = knn_data.indices[:, :k_eff]
    valid = (knn_data.valid[:, :k_eff] if knn_data.valid is not None else (indices >= 0)) & (indices >= 0)
    safe_idx = np.where(valid, indices, 0)

    neighbor_labels = train_labels[safe_idx]
    disagreements = (neighbor_labels != train_labels[:, np.newaxis]).astype(np.float32) * valid

    counts = np.sum(valid, axis=1)
    has_valid = counts > 0
    if not np.all(has_valid):
        warnings.warn(f"{int(np.sum(~has_valid))} sample(s) had 0 valid neighbours in deep_knn; assigning 0.5.", RuntimeWarning)

    scores = np.full(n_train, 0.5, dtype=np.float32)
    scores[has_valid] = (np.sum(disagreements[has_valid], axis=1) / counts[has_valid]).astype(np.float32)
    return scores

