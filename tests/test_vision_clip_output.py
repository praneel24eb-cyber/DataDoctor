from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from datadoctor.extractors import vision


class _Batch(dict):
    def to(self, device: str):
        return self


class _FakeCLIPModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(projection_dim=512)
        self.visual_projection = nn.Linear(7, 512, bias=False)

    def get_image_features(self, **kwargs):
        batch_size = kwargs["pixel_values"].shape[0]
        # Transformers 5 returns an output object with an unprojected pooler.
        return SimpleNamespace(pooler_output=torch.ones((batch_size, 7)))


class _FakeProcessor:
    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        return _Batch(pixel_values=torch.zeros((len(images), 3, 4, 4)))


def test_clip_pooler_output_is_projected_to_config_dimension(monkeypatch):
    model = _FakeCLIPModel()
    monkeypatch.setattr(vision.AutoImageProcessor, "from_pretrained", lambda *a, **k: _FakeProcessor())
    monkeypatch.setattr(vision.AutoModel, "from_pretrained", lambda *a, **k: model)

    images = np.zeros((3, 4, 4, 3), dtype=np.uint8)
    embeddings = vision.extract_vision_embeddings(images, "clip_vitb32", batch_size=2, device="cpu")

    assert embeddings.shape == (3, 512)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6)
