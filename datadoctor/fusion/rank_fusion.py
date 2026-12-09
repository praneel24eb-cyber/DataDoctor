"""Backward-compatible entry points for rank fusion.

New code should import :mod:`datadoctor.fusion.rrf`; this module remains for
the public API used by earlier project phases.
"""

from datadoctor.fusion.rrf import (
    compute_rrf_fusion,
    reciprocal_rank_fusion,
    scores_to_ranks_and_percentiles,
    strict_rank,
)


def compute_rank_fusion(*args, **kwargs):
    """Compatibility alias for :func:`compute_rrf_fusion`."""
    return compute_rrf_fusion(*args, **kwargs)


__all__ = [
    "compute_rank_fusion",
    "compute_rrf_fusion",
    "reciprocal_rank_fusion",
    "scores_to_ranks_and_percentiles",
    "strict_rank",
]

