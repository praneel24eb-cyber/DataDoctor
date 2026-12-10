from pathlib import Path
import hashlib
import logging
import time
from typing import Optional, Union
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from transformers import AutoImageProcessor, AutoModel

from datadoctor.extractors.cache import (
    load_cached_embeddings,
    record_cache_access,
    save_cached_embeddings,
)

VISION_BACKBONES = {
    "dinov2_vits14": {
        "model_name": "facebook/dinov2-small",
        "dim": 384,
    },
    "clip_vitb32": {
        "model_name": "openai/clip-vit-base-patch32",
        "dim": 512,
    },
    "resnet50_tv": {
        "dim": 2048,
    },
}


def _record_extraction_seconds(cache_stats: Optional[dict], backbone_id: str, seconds: float) -> None:
    if cache_stats is None:
        return
    counts = cache_stats.setdefault(backbone_id, {"hits": 0, "misses": 0})
    counts["extraction_seconds"] = float(counts.get("extraction_seconds", 0.0)) + float(seconds)


def extract_vision_embeddings(
    images_uint8: np.ndarray,
    backbone_id: str,
    cache_path: Optional[Union[str, Path]] = None,
    batch_size: int = 128,
    device: Optional[str] = None,
    model_revision: str = "main",
    cache_stats: Optional[dict] = None,
) -> np.ndarray:
    """Extracts L2-normalized dense vision embeddings with disk cache support.
    
    Args:
        images_uint8: Array of shape (N, H, W, C) in uint8 [0, 255].
        backbone_id: 'dinov2_vits14', 'clip_vitb32', or 'resnet50_tv'.
        cache_path: Optional path to save/load .npy float16 cache.
    """
    cache_metadata = {
        "format_version": 2,
        "content_sha1": hashlib.sha1(np.ascontiguousarray(images_uint8).tobytes()).hexdigest(),
        "backbone_id": backbone_id,
        "model_id": VISION_BACKBONES.get(backbone_id, {}).get("model_name", "torchvision:resnet50:DEFAULT"),
        "extractor_version": "2",
        "model_revision": model_revision,
    }
    if cache_path is not None and Path(cache_path).exists():
        try:
            cached = load_cached_embeddings(cache_path, expected_metadata=cache_metadata)
            record_cache_access(cache_stats, backbone_id, "hit")
            return cached
        except ValueError as exc:
            logging.getLogger(__name__).warning("Ignoring invalid embedding cache %s: %s", cache_path, exc)
    if cache_path is not None:
        record_cache_access(cache_stats, backbone_id, "miss")
    extraction_started = time.perf_counter()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    from datadoctor.extractors.runtime import configure_cpu_threads
    configure_cpu_threads(device)
    if str(device).startswith("cpu"):
        batch_size = min(batch_size, 32)

    if backbone_id == "resnet50_tv":
        weights = ResNet50_Weights.DEFAULT
        preprocess = weights.transforms()
        model = resnet50(weights=weights).to(device)
        # Remove classification head to get 2048-d pool5 features
        model.fc = torch.nn.Identity()
        model.eval()

        all_embs = []
        with torch.no_grad():
            for i in range(0, len(images_uint8), batch_size):
                batch = images_uint8[i : i + batch_size]
                # Convert (B, H, W, C) to (B, C, H, W) float in [0, 1]
                t_batch = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
                t_batch = preprocess(t_batch).to(device)
                feats = model(t_batch)
                feats = F.normalize(feats, p=2, dim=1)
                all_embs.append(feats.cpu().numpy().astype(np.float32))

        emb = np.concatenate(all_embs, axis=0)
        if cache_path is not None:
            save_cached_embeddings(cache_path, emb, metadata=cache_metadata)
        _record_extraction_seconds(cache_stats, backbone_id, time.perf_counter() - extraction_started)
        return emb

    if backbone_id not in VISION_BACKBONES:
        raise ValueError(f"Unknown vision backbone_id: {backbone_id}. Choose from {list(VISION_BACKBONES.keys())}")

    model_name = VISION_BACKBONES[backbone_id]["model_name"]
    processor = AutoImageProcessor.from_pretrained(model_name, revision=model_revision)
    model = AutoModel.from_pretrained(model_name, revision=model_revision).to(device)
    model.eval()

    all_embs = []
    n_batches = (len(images_uint8) + batch_size - 1) // batch_size
    report_every = max(1, n_batches // 10)
    with torch.no_grad():
        for batch_no, i in enumerate(range(0, len(images_uint8), batch_size), start=1):
            batch = list(images_uint8[i : i + batch_size])
            inputs = processor(images=batch, return_tensors="pt").to(device)
            if hasattr(model, "get_image_features"):
                # CLIP vision model
                image_features = model.get_image_features(**inputs)
                # Transformers >= 5 returns a BaseModelOutputWithPooling instead
                # of a tensor. Its pooled output is the unprojected CLS feature.
                feats = getattr(image_features, "pooler_output", image_features)
                projection_dim = int(model.config.projection_dim)
                if feats.shape[-1] != projection_dim:
                    feats = model.visual_projection(feats)
                    if feats.shape[-1] != projection_dim:
                        raise ValueError(
                            "CLIP visual projection produced dimension "
                            f"{feats.shape[-1]}, expected {projection_dim}"
                        )
            else:
                out = model(**inputs)
                # DINOv2 uses pooler_output or CLS token [0]
                feats = out.last_hidden_state[:, 0]
            feats = F.normalize(feats, p=2, dim=1)
            all_embs.append(feats.cpu().numpy().astype(np.float32))
            if batch_no == 1 or batch_no % report_every == 0 or batch_no == n_batches:
                logging.getLogger(__name__).info("%s embedding extraction: batch %d/%d", backbone_id, batch_no, n_batches)

    emb = np.concatenate(all_embs, axis=0)
    if cache_path is not None:
        save_cached_embeddings(cache_path, emb, metadata=cache_metadata)
    _record_extraction_seconds(cache_stats, backbone_id, time.perf_counter() - extraction_started)
    return emb

