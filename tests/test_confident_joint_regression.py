"""Regression coverage for calibrated Confident Joint estimation."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from datadoctor.baselines.cleanlab_wrap import estimate_confident_joint_and_noise_rate


def test_confident_joint_recovers_symmetric_noise_on_gaussian_data():
    rng = np.random.default_rng(2026)
    n_classes = 4
    n_samples = 16_000
    labels_clean = np.arange(n_samples, dtype=np.int64) % n_classes
    means = np.eye(n_classes, dtype=np.float64) * 2.8
    features = means[labels_clean] + rng.normal(size=(n_samples, n_classes))

    # Fit the linear probe on an independent clean partition, then measure its
    # clean accuracy on the partition used for confident-joint estimation.
    order = rng.permutation(n_samples)
    train_idx, eval_idx = order[:8_000], order[8_000:]
    probe = LogisticRegression(max_iter=500).fit(features[train_idx], labels_clean[train_idx])
    pred_probs = probe.predict_proba(features[eval_idx])
    clean_accuracy = accuracy_score(labels_clean[eval_idx], pred_probs.argmax(axis=1))
    assert 0.92 <= clean_accuracy <= 0.96

    labels_noisy = labels_clean[eval_idx].copy()
    flipped = rng.random(len(eval_idx)) < 0.20
    offsets = rng.integers(1, n_classes, size=int(flipped.sum()))
    labels_noisy[flipped] = (labels_noisy[flipped] + offsets) % n_classes
    true_noise_rate = float(flipped.mean())

    confident_joint, eta_hat = estimate_confident_joint_and_noise_rate(labels_noisy, pred_probs)

    assert confident_joint.shape == (n_classes, n_classes)
    np.testing.assert_allclose(confident_joint.sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(eta_hat, 1.0 - np.trace(confident_joint), atol=1e-12)
    assert abs(eta_hat - true_noise_rate) <= 0.03

