import warnings
import numpy as np
from datadoctor.schema import DatasetArtifact


def compute_simifeat_scores(
    artifact: DatasetArtifact,
    backbone_key: str = "A",
    k: int = 15,
) -> np.ndarray:
    """Zhu et al. (ICML 2022) SimiFeat-R local consensus baseline.
    
    Measures local representation disagreement over valid neighbours:
    S_simifeat(i) = 1.0 - \\frac{\\sum_{j \\in \\mathcal{N}_k(i), \\tilde{y}_j = \\tilde{y}_i} s_{ij}}{\\sum_{j \\in \\mathcal{N}_k(i)} s_{ij}}
    Higher score = MORE suspicious. Samples with 0 valid neighbours receive 0.5.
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
        warnings.warn(f"No valid k-NN neighbours available for simifeat_r ({backbone_key!r}); returning 0.5.", RuntimeWarning)
        return np.full(n_train, 0.5, dtype=np.float32)

    indices = knn_data.indices[:, :k_eff]
    valid = (knn_data.valid[:, :k_eff] if knn_data.valid is not None else (indices >= 0)) & (indices >= 0)
    safe_idx = np.where(valid, indices, 0)
    sims = np.where(valid, np.maximum(knn_data.similarities[:, :k_eff], 1e-6), 0.0)

    neighbor_labels = train_labels[safe_idx]
    agreements = (neighbor_labels == train_labels[:, np.newaxis]).astype(np.float32) * valid

    denom = np.sum(sims, axis=1)
    has_valid = denom > 0.0
    if not np.all(has_valid):
        warnings.warn(f"{int(np.sum(~has_valid))} sample(s) had 0 valid neighbours in simifeat_r; assigning 0.5.", RuntimeWarning)

    scores = np.full(n_train, 0.5, dtype=np.float32)
    agreement_score = np.sum(sims[has_valid] * agreements[has_valid], axis=1) / denom[has_valid]
    scores[has_valid] = (1.0 - agreement_score).astype(np.float32)
    return scores

