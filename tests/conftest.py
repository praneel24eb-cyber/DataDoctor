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


@pytest.fixture(autouse=True)
def _pca_map_unless_marked(request, monkeypatch):
    """UMAP (with numba compilation) is slow; tests use the PCA map unless marked `umap`."""
    if request.node.get_closest_marker("umap") is None:
        from datadoctor import service

        monkeypatch.setattr(service, "UMAP_MIN_ROWS", 10**9)


_LOCAL_HOSTS = ("127.0.0.1", "::1", "localhost")


@pytest.fixture(autouse=True)
def _offline_unless_marked_network(request, monkeypatch):
    """Tests not marked `network` run offline: Hugging Face is told so, any outside
    connection fails at once instead of hanging the run, and no real API key or
    .env file is visible."""
    if request.node.get_closest_marker("network"):
        yield
        return
    import socket

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    # Never see the developer's real API keys or .env: live providers start "no key" in tests.
    monkeypatch.setenv("DATADOCTOR_DOTENV", str(request.config.rootpath / "tests" / "__no_such_dotenv__"))
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    original = socket.socket.connect

    def guarded(sock, address, *args, **kwargs):
        if isinstance(address, tuple) and address and str(address[0]) not in _LOCAL_HOSTS:
            raise OSError(f"network blocked in tests not marked 'network': {address!r}")
        return original(sock, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    yield
