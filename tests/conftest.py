"""Shared test helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

FIXTURE_INPUTS = Path(__file__).resolve().parent / "fixtures" / "inputs"


class HashExtractor:
    """Offline stand-in for a text backbone: a deterministic vector per text, with a call log."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.calls: list[str] = []

    def __call__(self, texts, backbone_id, *, fit_mask, model_revision):
        self.calls.append(backbone_id)
        rows = []
        for t in texts:
            seed = int(hashlib.sha1(f"{backbone_id}|{t}".encode("utf-8")).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).standard_normal(self.dim)
            rows.append(v / np.linalg.norm(v))
        return np.asarray(rows, dtype=np.float32)


@pytest.fixture
def fake_extractor(monkeypatch) -> HashExtractor:
    from datadoctor import service

    fake = HashExtractor()
    monkeypatch.setattr(service, "_extract", fake)
    return fake
