import hashlib
import json
import os
from pathlib import Path
from typing import Union
import numpy as np
from typing import MutableMapping, Optional


def record_cache_access(
    cache_stats: Optional[MutableMapping[str, dict[str, int]]], backbone: str, outcome: str
) -> None:
    if cache_stats is None:
        return
    if outcome not in {"hit", "miss"}:
        raise ValueError(f"Unsupported cache outcome: {outcome}")
    counts = cache_stats.setdefault(str(backbone), {"hits": 0, "misses": 0})
    counts["hits" if outcome == "hit" else "misses"] += 1


def record_cache_duration(
    cache_stats: Optional[MutableMapping[str, dict[str, int | float]]],
    backbone: str,
    field: str,
    seconds: float,
) -> None:
    if cache_stats is None:
        return
    counts = cache_stats.setdefault(str(backbone), {"hits": 0, "misses": 0})
    counts[field] = float(counts.get(field, 0.0)) + float(seconds)


def compute_sha1_hash(data: Union[str, bytes, np.ndarray]) -> str:
    """Computes SHA-1 hash for string, bytes, or numpy uint8 image buffer.
    
    Conventions:
    - Text: hashlib.sha1(" ".join(text.lower().strip().split()).encode("utf-8")).hexdigest()
    - Image uint8: hashlib.sha1(image_uint8.tobytes()).hexdigest()
    - Raw bytes: hashlib.sha1(data).hexdigest()
    """
    if isinstance(data, str):
        normalized_text = " ".join(data.lower().strip().split()).encode("utf-8")
        return hashlib.sha1(normalized_text).hexdigest()
    elif isinstance(data, np.ndarray):
        return hashlib.sha1(data.tobytes()).hexdigest()
    elif isinstance(data, bytes):
        return hashlib.sha1(data).hexdigest()
    else:
        raise TypeError(f"Unsupported data type for hashing: {type(data)}")


def save_cached_embeddings(path: Union[str, Path], emb: np.ndarray, metadata: dict | None = None) -> Path:
    """Saves embeddings to disk in float16 precision to minimize footprint.
    
    Embeddings are L2 normalized before saving.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # L2 normalize first
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    normed_emb = emb / np.maximum(norms, 1e-12)
    
    # Save as float16
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    np.save(tmp, normed_emb.astype(np.float16))
    os.replace(tmp, path)
    sidecar = path.with_suffix(path.suffix + ".json")
    meta_tmp = sidecar.with_name(f".{sidecar.name}.{os.getpid()}.tmp")
    meta_tmp.write_text(json.dumps(metadata or {"format_version": 1, "shape": list(emb.shape)}, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(meta_tmp, sidecar)
    return path


def load_cached_embeddings(path: Union[str, Path], expected_metadata: dict | None = None) -> np.ndarray:
    """Loads cached embeddings, casts to float32 and restores strict unit L2 norm.
    
    MANDATORY INVARIANT: float16 quantization drift can degrade unit-norm dot products.
    Immediately upon loading, cast to float32 and re-normalize:
    Z <- Z / max(||Z||_2, 1e-12)
    """
    path = Path(path)
    path = Path(path)
    if expected_metadata is not None:
        sidecar = path.with_suffix(path.suffix + ".json")
        if not sidecar.exists():
            raise ValueError(f"Embedding cache metadata missing for {path}; re-extraction required.")
        actual = json.loads(sidecar.read_text(encoding="utf-8"))
        if actual != expected_metadata:
            raise ValueError(f"Embedding cache metadata mismatch for {path}; re-extraction required.")
    emb = np.load(path).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)

