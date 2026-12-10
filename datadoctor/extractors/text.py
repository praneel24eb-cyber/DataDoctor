from pathlib import Path
import hashlib
import logging
import time
from typing import List, Optional, Union
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

from datadoctor.extractors.cache import (
    load_cached_embeddings,
    record_cache_access,
    record_cache_duration,
    save_cached_embeddings,
)

TEXT_BACKBONES = {
    "minilm_l6": {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
    },
    "bge_small": {
        "model_name": "BAAI/bge-small-en-v1.5",
        "dim": 384,
    },
    "tfidf_svd384": {
        "dim": 384,
        "max_features": 20000,
    },
    # Optional multilingual profile (DD11): A and B for non-English text.
    "multilingual_minilm_l12": {
        "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "dim": 384,
    },
    "multilingual_e5_small": {
        "model_name": "intfloat/multilingual-e5-small",
        "dim": 384,
        # E5 models are trained with an input prefix; "query: " is the
        # recommended one for symmetric tasks such as classification.
        "input_prefix": "query: ",
    },
}


def _mean_pooling(model_output, attention_mask: torch.Tensor) -> torch.Tensor:
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask


def text_cache_metadata(
    texts: List[str],
    backbone_id: str,
    model_revision: str = "main",
    fit_mask: Optional[np.ndarray] = None,
) -> dict:
    """Sidecar metadata that identifies a cached text-embedding matrix.

    Shared by :func:`extract_text_embeddings` and the product service layer so
    both read and write interchangeable cache files.
    """
    return {
        "format_version": 2,
        "content_sha1": hashlib.sha1("\n".join(map(str, texts)).encode("utf-8")).hexdigest(),
        "backbone_id": backbone_id,
        "model_id": TEXT_BACKBONES.get(backbone_id, {}).get("model_name", backbone_id),
        "model_revision": model_revision,
        "extractor_version": "2",
        "max_length": 256 if backbone_id != "tfidf_svd384" else None,
        "fit_mask_sha1": hashlib.sha1(np.asarray(fit_mask, dtype=bool).tobytes()).hexdigest() if fit_mask is not None else "all",
    }


def extract_text_embeddings(
    texts: List[str],
    backbone_id: str,
    cache_path: Optional[Union[str, Path]] = None,
    batch_size: int = 256,
    device: Optional[str] = None,
    fit_mask: Optional[np.ndarray] = None,
    model_revision: str = "main",
    cache_stats: Optional[dict] = None,
) -> np.ndarray:
    """Extracts L2-normalized dense text embeddings with disk cache support.

    Backbones:
    - minilm_l6: sentence-transformers/all-MiniLM-L6-v2 (Backbone A)
    - bge_small: BAAI/bge-small-en-v1.5 (Backbone B)
    - tfidf_svd384: TF-IDF + TruncatedSVD (Backbone C, fit on train split when fit_mask is set)
    """
    resolved_cache: Optional[Path] = None
    cache_metadata = text_cache_metadata(texts, backbone_id, model_revision=model_revision, fit_mask=fit_mask)
    if cache_path is not None:
        resolved_cache = Path(cache_path)
        if backbone_id == "tfidf_svd384" and fit_mask is not None and "fit=" not in resolved_cache.stem:
            resolved_cache = resolved_cache.with_name(f"{resolved_cache.stem}_fit=train{resolved_cache.suffix}")
        if resolved_cache.exists():
            try:
                cached = load_cached_embeddings(resolved_cache, expected_metadata=cache_metadata)
                record_cache_access(cache_stats, backbone_id, "hit")
                return cached
            except ValueError as exc:
                logging.getLogger(__name__).warning("Ignoring invalid embedding cache %s: %s", resolved_cache, exc)
        record_cache_access(cache_stats, backbone_id, "miss")

    extraction_started = time.perf_counter()
    if backbone_id == "tfidf_svd384":
        vectorizer = TfidfVectorizer(max_features=20000, stop_words="english")
        if fit_mask is not None:
            mask = np.asarray(fit_mask, dtype=bool)
            if mask.shape != (len(texts),):
                raise ValueError(f"fit_mask must have length {len(texts)}, got {mask.shape}")
            fit_texts = [t for t, keep in zip(texts, mask) if keep]
            if not fit_texts:
                raise ValueError("fit_mask must select at least one training sample.")
            tfidf_fit = vectorizer.fit_transform(fit_texts)
            tfidf_all = vectorizer.transform(texts)
        else:
            tfidf_fit = vectorizer.fit_transform(texts)
            tfidf_all = tfidf_fit
        n_components = min(384, tfidf_fit.shape[1] - 1 if tfidf_fit.shape[1] > 1 else 1)
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        svd.fit(tfidf_fit)
        emb = svd.transform(tfidf_all).astype(np.float32)
        # Pad with zeros if n_components < 384 (e.g. small synthetic test datasets)
        if emb.shape[1] < 384:
            pad = np.zeros((emb.shape[0], 384 - emb.shape[1]), dtype=np.float32)
            emb = np.hstack([emb, pad])
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-12)
        if resolved_cache is not None:
            save_cached_embeddings(resolved_cache, emb, metadata=cache_metadata)
        record_cache_duration(cache_stats, backbone_id, "extraction_seconds", time.perf_counter() - extraction_started)
        return emb

    if backbone_id not in TEXT_BACKBONES:
        raise ValueError(f"Unknown text backbone_id: {backbone_id}. Choose from {list(TEXT_BACKBONES.keys())}")

    model_name = TEXT_BACKBONES[backbone_id]["model_name"]
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    from datadoctor.extractors.runtime import configure_cpu_threads
    configure_cpu_threads(device)
    if str(device).startswith("cpu"):
        batch_size = min(batch_size, 32)

    prefix = TEXT_BACKBONES[backbone_id].get("input_prefix", "")
    if prefix:
        texts = [prefix + str(t) for t in texts]

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    model = AutoModel.from_pretrained(model_name, revision=model_revision).to(device)
    model.eval()

    all_embs = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    report_every = max(1, n_batches // 20)
    with torch.no_grad():
        for batch_no, i in enumerate(range(0, len(texts), batch_size), start=1):
            batch_texts = texts[i : i + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            out = model(**encoded)
            pooled = _mean_pooling(out, encoded["attention_mask"])
            normalized = F.normalize(pooled, p=2, dim=1)
            all_embs.append(normalized.cpu().numpy().astype(np.float32))
            if batch_no == 1 or batch_no % report_every == 0 or batch_no == n_batches:
                logging.getLogger(__name__).info("%s embedding extraction: batch %d/%d", backbone_id, batch_no, n_batches)

    emb = np.concatenate(all_embs, axis=0)
    if resolved_cache is not None:
        save_cached_embeddings(resolved_cache, emb, metadata=cache_metadata)
    record_cache_duration(cache_stats, backbone_id, "extraction_seconds", time.perf_counter() - extraction_started)
    return emb

