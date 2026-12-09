"""Mean-rank / mean-percentile fusion ablation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def mean_percentile_fusion(
    percentiles: Mapping[str, np.ndarray], view_names: Sequence[str] = ("v1", "v2", "v3")
) -> np.ndarray:
    """Average suspicion percentiles for the requested train-local views."""
    if not view_names:
        raise ValueError("at least one view is required")
    arrays = [np.asarray(percentiles[name], dtype=np.float64) for name in view_names]
    shape = arrays[0].shape
    if len(shape) != 1 or any(values.shape != shape for values in arrays):
        raise ValueError("all percentiles must be one-dimensional arrays of equal length")
    return np.mean(np.stack(arrays, axis=0), axis=0)


def mean_rank_fusion(
    ranks: Mapping[str, np.ndarray], view_names: Sequence[str] = ("v1", "v2", "v3")
) -> np.ndarray:
    """Return negative mean rank so larger output remains more suspicious."""
    if not view_names:
        raise ValueError("at least one view is required")
    arrays = [np.asarray(ranks[name], dtype=np.float64) for name in view_names]
    shape = arrays[0].shape
    if len(shape) != 1 or any(values.shape != shape for values in arrays):
        raise ValueError("all ranks must be one-dimensional arrays of equal length")
    return -np.mean(np.stack(arrays, axis=0), axis=0)
