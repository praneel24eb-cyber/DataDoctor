"""Text-only AG News LLM judge with clean-medoid retrieval context."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np

from datadoctor.detectors.v2_knn import build_knn_index
from datadoctor.router.sqlite_cache import LLMCacheDB
from datadoctor.schema import DatasetArtifact

try:  # Optional until a live provider is used.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - covered by the installed llm extra
    load_dotenv = None


BLIND_PROMPT_TEMPLATE = (
    "You are an expert dataset auditor. Classify the TARGET TEXT into exactly one "
    "of these valid categories: {class_names}.\n\nVerified reference examples:\n{reference_block}\n\n"
    "TARGET TEXT: \"{target_text}\"\n\nRespond ONLY with valid JSON matching this exact schema:\n"
    "{{\"label\": \"<exact category name>\", \"confidence\": 0.95, \"rationale\": \"<one concise sentence>\"}}"
)
ANCHORED_PROMPT_TEMPLATE = (
    "You are an expert dataset auditor. Classify the TARGET TEXT into exactly one "
    "of these valid categories: {class_names}.\n\nVerified reference examples:\n{reference_block}\n\n"
    "The dataset's current label is \"{given_label}\". Treat it only as a claim to verify; do not assume it is correct.\n"
    "TARGET TEXT: \"{target_text}\"\n\nRespond ONLY with valid JSON matching this exact schema:\n"
    "{{\"label\": \"<exact category name>\", \"confidence\": 0.95, \"rationale\": \"<one concise sentence>\"}}"
)


class LLMClient(Protocol):
    def complete(self, prompt: str, *, model_id: str) -> Tuple[str, int, int]: ...


@dataclass
class DeterministicMockLLMClient:
    """No-network, repeatable client used by unit tests."""
    class_names: List[str]

    def complete(self, prompt: str, *, model_id: str) -> Tuple[str, int, int]:
        target_match = re.search(r'TARGET TEXT: "(.*?)"', prompt, flags=re.DOTALL)
        target = target_match.group(1) if target_match else prompt
        lower = target.lower()
        label = next((name for name in self.class_names if name.lower() in lower), None)
        if label is None:
            label = self.class_names[int(hashlib.sha1(target.encode("utf-8")).hexdigest(), 16) % len(self.class_names)]
        return json.dumps({"label": label, "confidence": 0.85, "rationale": "Deterministic offline classification."}), 80, 30


def _train_texts(artifact: DatasetArtifact) -> List[str]:
    return [text for text, is_train in zip(artifact.raw_references, artifact.train_mask) if is_train]


def extract_clean_medoids(artifact: DatasetArtifact, backbone_key: str = "A") -> Tuple[List[int], str, str]:
    """Return one static, clean-cluster medoid per class (train-local indices)."""
    if backbone_key not in artifact.embeddings:
        raise KeyError(f"Embeddings for backbone {backbone_key!r} are required for medoids.")
    n_train, train_mask = artifact.n_train, artifact.train_mask
    if n_train == 0:
        raise ValueError("Cannot extract medoids without training samples.")
    labels = np.asarray(artifact.given_labels[train_mask], dtype=np.int64)
    embeddings = np.asarray(artifact.embeddings[backbone_key][train_mask], dtype=np.float32)
    if embeddings.shape[0] != n_train:
        raise ValueError("Embedding rows must align with artifact samples.")
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    u_rrf = np.zeros(n_train) if artifact.u_rrf is None else np.asarray(artifact.u_rrf)
    if u_rrf.shape != (n_train,):
        raise ValueError("u_rrf must be train-local.")
    knn = artifact.knn_cache.get(backbone_key)
    if knn is None:
        knn = build_knn_index(embeddings, artifact.sha1_hashes[train_mask], k_max=min(15, max(0, n_train - 1)))
        artifact.knn_cache[backbone_key] = knn
    neighbor_count = min(5, knn.indices.shape[1])
    agrees = np.zeros(n_train, dtype=bool)
    if neighbor_count:
        agrees = np.all(labels[knn.indices[:, :neighbor_count]] == labels[:, None], axis=1)
    texts, hashes = _train_texts(artifact), artifact.sha1_hashes[train_mask]
    medoids, medoid_hashes, lines = [], [], []
    for class_index, class_name in enumerate(artifact.class_names):
        all_class = np.flatnonzero(labels == class_index)
        if not all_class.size:
            raise ValueError(f"No train examples available for class {class_name!r}.")
        candidates = all_class[(u_rrf[all_class] < 0.25) & agrees[all_class]]
        if not candidates.size:
            candidates = all_class
        vectors = embeddings[candidates]
        centroid = vectors.mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        chosen = int(candidates[np.argmax(vectors @ centroid)])
        medoids.append(chosen)
        medoid_hashes.append(str(hashes[chosen]))
        clean_text = " ".join(str(texts[chosen]).split())[:500]
        lines.append(f'- [{class_name}]: "{clean_text}"')
    return medoids, "\n".join(lines), hashlib.sha1("|".join(medoid_hashes).encode("utf-8")).hexdigest()


def _parse_response(raw_response: str, class_names: List[str]) -> Tuple[str, float, str]:
    match = re.search(r"\{.*?\}", raw_response, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            label, confidence = str(parsed["label"]).strip(), float(parsed["confidence"])
            if label.casefold() in {name.casefold() for name in class_names}:
                return label, float(np.clip(confidence, 0.0, 1.0)), str(parsed.get("rationale", "")).strip()
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return class_names[0], 0.0, "Invalid LLM JSON response."


def _live_completion(provider: str, model_id: str, prompt: str) -> Tuple[str, int, int]:
    if load_dotenv is not None:
        # Search upward from the current working directory; never overwrite an
        # explicitly exported shell variable.
        load_dotenv(override=False)
    if provider == "groq":
        try:
            from groq import Groq
        except ImportError as exc:
            raise ImportError("Groq live runs require `pip install groq`.") from exc
        response = Groq(api_key=os.environ.get("GROQ_API_KEY")).chat.completions.create(model=model_id, messages=[{"role": "user", "content": prompt}], temperature=0.0)
        return response.choices[0].message.content or "", int(response.usage.prompt_tokens or 0), int(response.usage.completion_tokens or 0)
    if provider == "gemini":
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError("Gemini live runs require `pip install google-generativeai`.") from exc
        genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
        return genai.GenerativeModel(model_id).generate_content(prompt).text or "", 0, 0
    raise ValueError(f"Unknown LLM provider {provider!r}.")


def run_llm_judge(artifact: DatasetArtifact, provider: str = "mock", model_id: Optional[str] = None,
                  allow_vision_stretch: bool = False, cache_db: Optional[LLMCacheDB] = None,
                  prompt_mode: str = "blind", client: Optional[LLMClient] = None) -> DatasetArtifact:
    """Judge train-local routes, using blind (default) or anchored prompts."""
    if artifact.modality != "text" and not allow_vision_stretch:
        raise ValueError("LLM Judge in MVP is scoped strictly to text datasets (AG News).")
    if artifact.route_bucket is None:
        raise KeyError("artifact.route_bucket must be assigned before running LLM Judge.")
    if prompt_mode not in {"blind", "anchored"}:
        raise ValueError("prompt_mode must be 'blind' or 'anchored'.")
    n_train, buckets = artifact.n_train, np.asarray(artifact.route_bucket)
    if buckets.shape != (n_train,):
        raise ValueError("route_bucket must be train-local.")
    defaults = {"groq": "llama-3.3-70b-versatile", "gemini": "gemini-2.5-flash", "mock": "deterministic-mock-v1"}
    model_id = model_id or defaults.get(provider)
    if model_id is None:
        raise ValueError(f"Unknown LLM provider {provider!r}.")
    cache_db = cache_db or LLMCacheDB()
    texts, labels, hashes = _train_texts(artifact), artifact.given_labels[artifact.train_mask], artifact.sha1_hashes[artifact.train_mask]
    _, references, medoids_hash = extract_clean_medoids(artifact)
    names = ', '.join(f'"{name}"' for name in artifact.class_names)
    template = BLIND_PROMPT_TEMPLATE if prompt_mode == "blind" else ANCHORED_PROMPT_TEMPLATE
    to_index = {name.casefold(): index for index, name in enumerate(artifact.class_names)}
    suggested, confidences, rationales = np.full(n_train, -1, dtype=np.int64), np.zeros(n_train, dtype=np.float32), [""] * n_train
    active_client = client or (DeterministicMockLLMClient(artifact.class_names) if provider == "mock" else None)
    for index in np.flatnonzero(buckets == "llm_judge"):
        cached = cache_db.get(str(hashes[index]), medoids_hash, model_id, prompt_mode)
        if cached is None:
            prompt = template.format(class_names=names, reference_block=references,
                                     target_text=str(texts[index]).replace('"', "\\\""),
                                     given_label=artifact.class_names[int(labels[index])])
            raw, input_tokens, output_tokens = (active_client.complete(prompt, model_id=model_id) if active_client is not None else _live_completion(provider, model_id, prompt))
            label, confidence, rationale = _parse_response(raw, artifact.class_names)
            cache_db.put(str(hashes[index]), medoids_hash, model_id, prompt_mode, prompt, raw, label, confidence, rationale, input_tokens, output_tokens)
        else:
            label, confidence, rationale = str(cached["suggested_label"]), float(cached["confidence"]), str(cached["rationale"])
        suggested[index], confidences[index], rationales[index] = to_index.get(label.casefold(), -1), confidence, rationale
    artifact.llm_suggested_label, artifact.llm_confidence, artifact.llm_rationale = suggested, confidences, rationales
    artifact.meta["llm_judge"] = {"provider": provider, "model_id": model_id, "prompt_mode": prompt_mode}
    return artifact


__all__ = ["ANCHORED_PROMPT_TEMPLATE", "BLIND_PROMPT_TEMPLATE", "DeterministicMockLLMClient", "extract_clean_medoids", "run_llm_judge"]
