"""Backward-compatible import path for the Phase 4 percentile router."""

from datadoctor.router.percentile_router import (
    RouterThresholds,
    adaptive_thresholds,
    assign_route_buckets,
)

__all__ = ["RouterThresholds", "adaptive_thresholds", "assign_route_buckets"]

