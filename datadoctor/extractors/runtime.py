"""Runtime tuning shared by extractors for predictable CPU inference."""
from __future__ import annotations

import os
import torch


def configure_cpu_threads(device: str) -> int | None:
    """Limit CPU oversubscription; override with DATA_DOCTOR_CPU_THREADS."""
    if not str(device).startswith("cpu"):
        return None
    raw = os.getenv("DATA_DOCTOR_CPU_THREADS")
    threads = int(raw) if raw else min(4, os.cpu_count() or 1)
    if threads < 1:
        raise ValueError("DATA_DOCTOR_CPU_THREADS must be a positive integer.")
    torch.set_num_threads(threads)
    return threads
