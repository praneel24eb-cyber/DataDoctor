from typing import Tuple, Optional
import numpy as np


def estimate_confident_joint_and_noise_rate(
    labels: np.ndarray,
    pred_probs: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """MIT-licensed implementation of Confident Joint estimation (Northcutt et al., 2021).
    
    Computes the calibrated confident joint distribution C_{s, y*} and estimates
    noise rate as ``1 - trace(C)``. Samples that do not exceed any class's
    confidence threshold are omitted from the raw confident joint, as in
    Northcutt et al. (2021).
    
    Does not require cleanlab to be installed.
    """
    labels = np.asarray(labels, dtype=np.int64)
    pred_probs = np.asarray(pred_probs, dtype=np.float64)
    if pred_probs.ndim != 2:
        raise ValueError("pred_probs must be a 2D array")
    n_samples, num_classes = pred_probs.shape
    if labels.shape != (n_samples,):
        raise ValueError("labels must have one entry per row of pred_probs")
    if np.any((labels < 0) | (labels >= num_classes)):
        raise ValueError("labels must be in [0, num_classes)")
    
    # 1. Compute per-class expected self-confidence thresholds t_j = E[p(y=j | x) | given_label = j]
    thresholds = np.zeros(num_classes, dtype=np.float64)
    for j in range(num_classes):
        mask = (labels == j)
        if np.any(mask):
            thresholds[j] = np.mean(pred_probs[mask, j])
        else:
            thresholds[j] = 1.0 / num_classes

    # 2. Count confident joint entries. Samples below every class threshold
    # are not confident for any latent class and are excluded.
    C = np.zeros((num_classes, num_classes), dtype=np.float64)
    for i in range(n_samples):
        s = labels[i]
        probs_i = pred_probs[i]
        # Candidate classes exceeding class threshold
        above_thresh = np.where(probs_i >= thresholds)[0]
        if len(above_thresh) > 0:
            best_c = above_thresh[np.argmax(probs_i[above_thresh])]
            C[s, best_c] += 1.0

    # 3. Calibrate each row to the number of examples carrying that given
    # label, then convert counts into a joint distribution.
    label_counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    row_counts = C.sum(axis=1)
    for cls in range(num_classes):
        if row_counts[cls] > 0:
            C[cls] *= label_counts[cls] / row_counts[cls]
    total = C.sum()
    C_normalized = C / total if total > 0 else C

    # 4. The off-diagonal mass of the calibrated joint is the estimated
    # fraction of label errors.
    estimated_noise_rate = float(1.0 - np.trace(C_normalized))

    return C_normalized, estimated_noise_rate


def compute_cleanlab_scores(
    labels: np.ndarray,
    pred_probs: np.ndarray,
) -> np.ndarray:
    """Computes Confident Learning label issue suspicion scores ranked by Normalized Margin.
    
    Flagged samples (off-diagonals) receive scores in [1.0, 2.0], ranked by normalized margin.
    Unflagged samples receive scores in [0.0, 1.0), ranked by normalized margin.
    Higher score = MORE suspicious.
    
    Uses cleanlab.filter.find_label_issues if cleanlab is installed;
    otherwise falls back to native MIT implementation.
    """
    n_samples, num_classes = pred_probs.shape
    scores = np.zeros(n_samples, dtype=np.float32)

    # Compute normalized margin: margin_i = p_{i, y_i} - max_{c != y_i} p_{i, c}
    margins = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        y_i = labels[i]
        p_given = pred_probs[i, y_i]
        other_probs = [pred_probs[i, c] for c in range(num_classes) if c != y_i]
        max_other = max(other_probs) if other_probs else 0.0
        margins[i] = p_given - max_other

    ranked_indices = None
    try:
        import cleanlab
        from cleanlab.filter import find_label_issues
        # Rank by normalized_margin as specified in PRD
        ranked_indices = find_label_issues(
            labels=labels,
            pred_probs=pred_probs,
            return_indices_ranked_by="normalized_margin",
        )
    except (ImportError, Exception):
        # Fallback to native MIT Confident Joint filtering
        C, _ = estimate_confident_joint_and_noise_rate(labels, pred_probs)
        # Class thresholds
        thresholds = np.zeros(num_classes, dtype=np.float64)
        for j in range(num_classes):
            mask = (labels == j)
            thresholds[j] = np.mean(pred_probs[mask, j]) if np.any(mask) else 1.0 / num_classes

        flagged = []
        for i in range(n_samples):
            s = labels[i]
            probs_i = pred_probs[i]
            above = np.where(probs_i >= thresholds)[0]
            if len(above) > 0:
                best_c = above[np.argmax(probs_i[above])]
            else:
                best_c = np.argmax(probs_i)
            # Flagged if assigned to a class other than given label s
            if best_c != s:
                flagged.append(i)

        if len(flagged) > 0:
            flagged = np.array(flagged, dtype=np.int64)
            # Sort flagged by margin ascending (most negative margin first = most suspicious)
            flagged_order = np.argsort(margins[flagged])
            ranked_indices = flagged[flagged_order]
        else:
            ranked_indices = np.array([], dtype=np.int64)

    # Assign scores
    flagged_set = set(ranked_indices.tolist())
    n_flagged = len(ranked_indices)

    # Flagged items get scores in [1.0, 2.0]
    for pos, idx in enumerate(ranked_indices):
        scores[idx] = float(2.0 - (pos / max(n_flagged, 1)))

    # Unflagged items get scores in [0.0, 1.0) based on margin
    # Smaller margin = more suspicious -> higher score
    for i in range(n_samples):
        if i not in flagged_set:
            # margins in [-1.0, 1.0], map to [0.0, 1.0)
            scores[i] = float(np.clip(1.0 - ((margins[i] + 1.0) / 2.0), 0.0, 0.9999))

    return scores

