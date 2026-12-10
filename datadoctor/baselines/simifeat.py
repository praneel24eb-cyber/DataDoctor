import warnings
import numpy as np
from datadoctor.schema import DatasetArtifact


def compute_simifeat_scores(
    artifact: DatasetArtifact,
    backbone_key: str = "A",
    k: int = 15,
) -> np.ndarray:
    """Zhu et al. (ICML 2022) SimiFeat-R ranking score.

    Form the similarity-weighted k-NN soft-label vector ``q_i`` and score the
    cosine between it and the one-hot given label. SimiFeat ranks low cosine
    as more likely corrupted; returning its negative log makes this API's
    direction consistent with other detectors (higher = more suspicious).
    Samples with no valid neighbours receive 0.5.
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
    weights = sims
    has_valid = np.sum(valid, axis=1) > 0
    if not np.all(has_valid):
        warnings.warn(f"{int(np.sum(~has_valid))} sample(s) had 0 valid neighbours in simifeat_r; assigning 0.5.", RuntimeWarning)

    scores = np.full(n_train, 0.5, dtype=np.float32)
    # SimiFeat's kNN soft label accumulates cosine similarity by class and is
    # L2-normalized. Its score for the given label is then the cosine to that
    # label's one-hot vector. Clamp the target cosine before log for numerical
    # safety; valid, nonnegative weights guarantee the cosine is in [0, 1].
    soft_labels = np.zeros((n_train, len(artifact.class_names)), dtype=np.float32)
    for class_id in range(len(artifact.class_names)):
        class_mask = (neighbor_labels == class_id) & valid
        soft_labels[:, class_id] = np.sum(np.where(class_mask, weights, 0.0), axis=1)

    soft_norm = np.linalg.norm(soft_labels, axis=1)
    usable = has_valid & (soft_norm > 0.0)
    row_idx = np.arange(n_train)[usable]
    given_label_cosine = soft_labels[row_idx, train_labels[usable]] / soft_norm[usable]
    scores[usable] = -np.log(np.maximum(given_label_cosine, 1e-8)).astype(np.float32)
    return scores

