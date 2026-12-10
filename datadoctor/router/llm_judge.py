"""Text-only AG News LLM judge with clean-medoid retrieval context."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Tuple
import warnings

import numpy as np

from datadoctor.detectors.v2_knn import build_knn_index
from datadoctor.router.llm_config import (
    TokenBucketRateLimiter,
    call_with_retry,
    compute_prompt_hash,
    compute_virtual_cost_usd,
    load_llm_config,
)
from datadoctor.router.sqlite_cache import LLMCacheDB
from datadoctor.schema import DatasetArtifact

try:  # Optional until a live provider is used.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - covered by the installed llm extra
    load_dotenv = None

PARSER_VERSION = "v2"

BLIND_PROMPT_TEMPLATE = (
    "You are an expert dataset auditor. Classify the TARGET TEXT into exactly one "
    "of these valid categories: {class_names}.\n\nVerified reference examples:\n{reference_block}\n\n"
    "TARGET TEXT: \"{target_text}\"\n\nRespond ONLY with valid JSON matching this exact schema:\n"
    "{{\"label\": \"<exact category name>\", \"confidence\": 0.95, \"rationale\": \"<one concise sentence>\"}}"
)
BLIND_NOREF_PROMPT_TEMPLATE = (
    "You are an expert dataset auditor. Classify the TARGET TEXT into exactly one "
    "of these valid categories: {class_names}.\n\n"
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
ANCHORED_NOREF_PROMPT_TEMPLATE = (
    "You are an expert dataset auditor. Classify the TARGET TEXT into exactly one "
    "of these valid categories: {class_names}.\n\n"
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


def _reference_line(class_name: str, text: str) -> str:
    clean_text = " ".join(str(text).split())[:500]
    return f'- [{class_name}]: "{clean_text}"'


def _train_texts(artifact: DatasetArtifact) -> List[str]:
    return [text for text, is_train in zip(artifact.raw_references, artifact.train_mask) if is_train]


def extract_clean_medoids(
    artifact: DatasetArtifact,
    backbone_key: str = "A",
) -> Tuple[List[Optional[int]], str, str, Dict[str, Any]]:
    """Select one clean-cluster medoid per class via strict Tier-1 -> Tier-2 -> no_trusted_reference.

    Tier 1 (PRD rule): ``u_rrf < 0.25`` and 5/5 valid neighbour agreement.
    Tier 2: ``u_rrf < 0.50`` and >= 4/5 valid neighbour agreement.
    Tier 3 (D10): No arbitrary fallback; class gets ``no_trusted_reference``.
    If any class lacks a medoid, the entire reference block is dropped so partial
    references never bias the judge.
    """
    if backbone_key not in artifact.embeddings:
        raise KeyError(f"Embeddings for backbone {backbone_key!r} are required for medoids.")
    n_train, train_mask = artifact.n_train, artifact.train_mask
    if n_train == 0:
        raise ValueError("Cannot extract medoids without training samples.")
    labels = np.asarray(artifact.given_labels[train_mask], dtype=np.int64)
    embeddings = np.asarray(artifact.embeddings[backbone_key][train_mask], dtype=np.float32)
    if embeddings.shape[0] != n_train:
        raise ValueError("Embedding rows must align with artifact samples.")
    embeddings = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    u_rrf = np.zeros(n_train) if artifact.u_rrf is None else np.asarray(artifact.u_rrf, dtype=np.float64)
    if u_rrf.shape != (n_train,):
        raise ValueError("u_rrf must be train-local.")

    knn = artifact.knn_cache.get(backbone_key)
    if knn is None:
        knn = build_knn_index(embeddings, artifact.sha1_hashes[train_mask], k_max=min(15, max(0, n_train - 1)))
        artifact.knn_cache[backbone_key] = knn

    neighbor_count = min(5, knn.indices.shape[1])
    tier1_ok = np.zeros(n_train, dtype=bool)
    tier2_ok = np.zeros(n_train, dtype=bool)
    if neighbor_count > 0:
        idx5 = knn.indices[:, :neighbor_count]
        valid5 = (knn.valid[:, :neighbor_count] if knn.valid is not None else (idx5 >= 0)) & (idx5 >= 0)
        safe5 = np.where(valid5, idx5, 0)
        matches = (labels[safe5] == labels[:, None]) & valid5
        valid_counts = np.sum(valid5, axis=1)
        agree_counts = np.sum(matches, axis=1)

        req_t1 = min(5, neighbor_count)
        req_t2 = max(1, min(4, neighbor_count)) if neighbor_count >= 2 else 1
        tier1_ok = (valid_counts == req_t1) & (agree_counts == req_t1)
        tier2_ok = (valid_counts >= req_t2) & (agree_counts >= req_t2)

    texts = _train_texts(artifact)
    hashes = artifact.sha1_hashes[train_mask]

    medoids: List[Optional[int]] = []
    medoid_hashes: List[str] = []
    lines: List[str] = []
    per_class_status: Dict[str, Any] = {}
    degraded = False

    for class_index, class_name in enumerate(artifact.class_names):
        all_class = np.flatnonzero(labels == class_index)
        if not all_class.size:
            per_class_status[class_name] = {
                "tier": 3,
                "status": "no_trusted_reference",
                "medoid_index": None,
                "u_rrf": None,
            }
            medoids.append(None)
            degraded = True
            continue

        tier1_cands = all_class[(u_rrf[all_class] < 0.25) & tier1_ok[all_class]]
        tier2_cands = all_class[(u_rrf[all_class] < 0.50) & tier2_ok[all_class]]

        if tier1_cands.size:
            candidates = tier1_cands
            tier_used, status_label = 1, "tier1_trusted"
        elif tier2_cands.size:
            candidates = tier2_cands
            tier_used, status_label = 2, "tier2_relaxed"
        else:
            per_class_status[class_name] = {
                "tier": 3,
                "status": "no_trusted_reference",
                "medoid_index": None,
                "u_rrf": None,
            }
            medoids.append(None)
            degraded = True
            continue

        vectors = embeddings[candidates]
        centroid = vectors.mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        chosen = int(candidates[np.argmax(vectors @ centroid)])
        medoids.append(chosen)
        medoid_hashes.append(str(hashes[chosen]))
        lines.append(_reference_line(class_name, texts[chosen]))
        per_class_status[class_name] = {
            "tier": tier_used,
            "status": status_label,
            "medoid_index": chosen,
            "u_rrf": float(u_rrf[chosen]),
        }

    status_summary = {"degraded": degraded, "per_class": per_class_status}
    if degraded:
        # D10: Drop entire reference block when any class lacks a trusted medoid.
        return medoids, "", "noref", status_summary
    return medoids, "\n".join(lines), hashlib.sha1("|".join(medoid_hashes).encode("utf-8")).hexdigest(), status_summary


def _parse_response(raw_response: str, class_names: List[str]) -> Tuple[Optional[str], float, str]:
    match = re.search(r"\{.*?\}", raw_response, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            label = str(parsed["label"]).strip()
            confidence = float(parsed["confidence"])
            canonical_map = {name.casefold(): name for name in class_names}
            if label.casefold() in canonical_map:
                return (
                    canonical_map[label.casefold()],
                    float(np.clip(confidence, 0.0, 1.0)),
                    str(parsed.get("rationale", "")).strip(),
                )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return None, 0.0, "Invalid LLM JSON response."


def _extract_gemini_tokens(response: Any) -> Tuple[int, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        in_tok = usage.get("prompt_token_count", 0) or 0
        out_tok = usage.get("candidates_token_count", 0) or 0
        return int(in_tok), int(out_tok)
    in_tok = getattr(usage, "prompt_token_count", 0) or 0
    out_tok = getattr(usage, "candidates_token_count", 0) or 0
    return int(in_tok), int(out_tok)


def _live_completion(
    provider: str,
    model_id: str,
    prompt: str,
    temperature: float = 0.0,
    *,
    max_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> Tuple[str, int, int]:
    """One live call. ``max_tokens`` / ``reasoning_effort`` are only sent when given (the product's guarded client
    passes them; the research runner does not, so its requests are unchanged)."""
    if load_dotenv is not None:
        load_dotenv(override=False)
    if provider == "groq":
        try:
            from groq import Groq
        except ImportError as exc:
            raise ImportError("Groq live runs require `pip install groq`.") from exc
        extra: Dict[str, Any] = {}
        if max_tokens is not None:
            extra["max_completion_tokens"] = int(max_tokens)
        if reasoning_effort is not None:
            extra["reasoning_effort"] = reasoning_effort
        response = Groq(api_key=os.environ.get("GROQ_API_KEY")).chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=float(temperature),
            **extra,
        )
        return (
            response.choices[0].message.content or "",
            int(getattr(response.usage, "prompt_tokens", 0) or 0),
            int(getattr(response.usage, "completion_tokens", 0) or 0),
        )
    if provider == "gemini":
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError("Gemini live runs require `pip install google-generativeai`.") from exc
        genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
        response = genai.GenerativeModel(model_id).generate_content(prompt)
        in_tok, out_tok = _extract_gemini_tokens(response)
        return getattr(response, "text", "") or "", in_tok, out_tok
    raise ValueError(f"Unknown LLM provider {provider!r}.")


def prompt_template(prompt_mode: str, reference_pool_degraded: bool) -> str:
    """The built-in prompt template for a prompt mode, with or without reference examples."""
    if reference_pool_degraded:
        return BLIND_NOREF_PROMPT_TEMPLATE if prompt_mode == "blind" else ANCHORED_NOREF_PROMPT_TEMPLATE
    return BLIND_PROMPT_TEMPLATE if prompt_mode == "blind" else ANCHORED_PROMPT_TEMPLATE


def prompt_hash_for(prompt_mode: str, reference_pool_degraded: bool, temperature: float) -> str:
    """Cache-key prompt hash ``run_llm_judge`` uses for the built-in templates."""
    return compute_prompt_hash(prompt_template(prompt_mode, reference_pool_degraded), temperature=temperature, parser_version=PARSER_VERSION)


@dataclass
class _JudgeSetup:
    provider_cfg: Dict[str, Any]
    model_id: str
    temperature: float
    texts: List[str]
    labels: np.ndarray
    hashes: np.ndarray
    ref_pool_status: Dict[str, Any]
    reference_pool_degraded: bool
    effective_prompt_mode: str
    template: str
    prompt_hash: str
    limit_refs: bool
    references_for: Callable[[int], Tuple[str, str]]


def _judge_setup(
    artifact: DatasetArtifact,
    provider: str,
    *,
    model_id: Optional[str],
    prompt_mode: str,
    llm_config: Optional[Dict[str, Any]],
    prompt_template_override: Optional[str],
    max_reference_classes: Optional[int],
    quiet: bool = False,
) -> _JudgeSetup:
    """Provider settings, prompt template and per-sample reference block: shared by judging and planning."""
    cfg = llm_config if llm_config is not None else load_llm_config()
    provider_cfg = cfg.get("providers", {}).get(provider)
    if provider_cfg is None:
        defaults = {"groq": "openai/gpt-oss-120b", "gemini": "gemini-2.5-flash", "mock": "deterministic-mock-v1"}
        if provider not in defaults:
            raise ValueError(f"Unknown LLM provider {provider!r}.")
        provider_cfg = {"model_id": defaults[provider], "temperature": 0.0, "max_rpm": 100000}

    model_id = model_id or provider_cfg["model_id"]
    temperature = float(provider_cfg.get("temperature", 0.0))

    texts = _train_texts(artifact)
    labels = artifact.given_labels[artifact.train_mask]
    hashes = artifact.sha1_hashes[artifact.train_mask]

    if quiet:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            medoid_indices, references, medoids_hash, ref_pool_status = extract_clean_medoids(artifact)
    else:
        medoid_indices, references, medoids_hash, ref_pool_status = extract_clean_medoids(artifact)
    reference_pool_degraded = bool(ref_pool_status["degraded"])

    effective_prompt_mode = f"{prompt_mode}_noref" if reference_pool_degraded else prompt_mode
    template = prompt_template_override if prompt_template_override is not None else prompt_template(prompt_mode, reference_pool_degraded)
    prompt_hash = compute_prompt_hash(template, temperature=temperature, parser_version=PARSER_VERSION)

    limit_refs = (
        max_reference_classes is not None
        and not reference_pool_degraded
        and len(artifact.class_names) > int(max_reference_classes)
    )
    if limit_refs:
        emb_train = np.asarray(artifact.embeddings["A"][artifact.train_mask], dtype=np.float32)
        emb_train = emb_train / np.maximum(np.linalg.norm(emb_train, axis=1, keepdims=True), 1e-12)
        medoid_vectors = emb_train[np.asarray(medoid_indices, dtype=np.int64)]

    def references_for(index: int) -> Tuple[str, str]:
        if not limit_refs:
            return references, medoids_hash
        sims = medoid_vectors @ emb_train[index]
        nearest = sorted(np.argsort(-sims, kind="mergesort")[: int(max_reference_classes)].tolist())
        lines = [_reference_line(artifact.class_names[c], texts[medoid_indices[c]]) for c in nearest]
        digest = hashlib.sha1("|".join(str(hashes[medoid_indices[c]]) for c in nearest).encode("utf-8")).hexdigest()
        return "\n".join(lines), digest

    return _JudgeSetup(
        provider_cfg=provider_cfg,
        model_id=model_id,
        temperature=temperature,
        texts=texts,
        labels=labels,
        hashes=hashes,
        ref_pool_status=ref_pool_status,
        reference_pool_degraded=reference_pool_degraded,
        effective_prompt_mode=effective_prompt_mode,
        template=template,
        prompt_hash=prompt_hash,
        limit_refs=limit_refs,
        references_for=references_for,
    )


def plan_llm_judge(
    artifact: DatasetArtifact,
    provider: str = "mock",
    *,
    model_id: Optional[str] = None,
    prompt_mode: str = "blind",
    degraded_reference_policy: Literal["noref", "human_queue"] = "noref",
    cache_db: Optional[LLMCacheDB] = None,
    llm_config: Optional[Dict[str, Any]] = None,
    max_reference_classes: Optional[int] = None,
    check_cache: bool = True,
) -> Dict[str, Any]:
    """What ``run_llm_judge`` would do on a routed artifact, without calling any LLM.

    Returns the routed count, how many of those are already in the cache for this
    provider's model, the planned (uncached) calls and the provider's rate limit.
    """
    if artifact.route_bucket is None:
        raise KeyError("artifact.route_bucket must be assigned before planning LLM calls.")
    setup = _judge_setup(
        artifact,
        provider,
        model_id=model_id,
        prompt_mode=prompt_mode,
        llm_config=llm_config,
        prompt_template_override=None,
        max_reference_classes=max_reference_classes,
        quiet=True,
    )
    routed = np.flatnonzero(np.asarray(artifact.route_bucket) == "llm_judge")
    to_human = setup.reference_pool_degraded and degraded_reference_policy == "human_queue"
    if check_cache:
        cache_db = cache_db or LLMCacheDB()
    keys: List[Dict[str, Any]] = []
    cached = 0
    if not to_human:
        for index in routed:
            _, sample_medoids_hash = setup.references_for(int(index))
            hit = check_cache and cache_db.get(
                str(setup.hashes[index]), sample_medoids_hash, setup.model_id, setup.effective_prompt_mode,
                prompt_hash=setup.prompt_hash,
            ) is not None
            cached += int(hit)
            keys.append({"train_index": int(index), "sample_sha1": str(setup.hashes[index]),
                         "medoids_hash": sample_medoids_hash, "cached": hit})
    n_judged = 0 if to_human else int(len(routed))
    return {
        "provider": provider,
        "model_id": setup.model_id,
        "max_rpm": float(setup.provider_cfg.get("max_rpm", 100000)),
        "routed": int(len(routed)),
        "judged": n_judged,
        "cached": int(cached),
        "planned_calls": int(n_judged - cached),
        "effective_prompt_mode": setup.effective_prompt_mode,
        "prompt_hash": setup.prompt_hash,
        "reference_pool_degraded": bool(setup.reference_pool_degraded),
        "routed_to_human_queue": bool(to_human),
        "virtual_cost_per_1m_input_tokens": float(setup.provider_cfg.get("virtual_cost_per_1m_input_tokens", 0.0)),
        "virtual_cost_per_1m_output_tokens": float(setup.provider_cfg.get("virtual_cost_per_1m_output_tokens", 0.0)),
        "keys": keys,
    }


def _not_judged_text(reason: str) -> str:
    return {
        "daily_limit": "Not judged (daily limit reached)",
        "provider_unavailable": "Not judged (the provider kept refusing calls)",
    }.get(reason, "Not judged (the live judge stopped)")


def run_llm_judge(
    artifact: DatasetArtifact,
    provider: str = "mock",
    model_id: Optional[str] = None,
    allow_vision_stretch: bool = False,
    cache_db: Optional[LLMCacheDB] = None,
    prompt_mode: str = "blind",
    client: Optional[LLMClient] = None,
    degraded_reference_policy: Literal["noref", "human_queue"] = "noref",
    llm_config: Optional[Dict[str, Any]] = None,
    rate_limiter: Optional[TokenBucketRateLimiter] = None,
    prompt_template_override: Optional[str] = None,
    max_reference_classes: Optional[int] = None,
    stop_exception: Optional[type] = None,
    on_answer: Optional[Callable[[int, str, str, float, str, str], None]] = None,
) -> DatasetArtifact:
    """Judge train-local routes, using blind (default), anchored, or reference-free prompts.

    ``max_reference_classes`` (product, many-class datasets): when the dataset
    has more classes than this, each prompt's reference block holds only the
    medoids of the classes nearest to the sample (backbone-A cosine to each
    class medoid). The class list in the prompt is unchanged. ``None`` (the
    default, used by the research runner) keeps the full block.

    ``stop_exception`` (product, live providers): an exception class (with a ``reason`` attribute) that the client raises
    when it must stop, e.g. a daily quota is used up. The judge then stops calling, keeps every answer received so far
    (they are already cached), and marks the remaining routed rows as not judged. ``None`` (the default) changes nothing.

    ``on_answer(train_index, origin, label_name, confidence, rationale, answered_at)`` (product): called as each row's
    answer is known; ``origin`` is "live", "cached" or "mock". ``None`` (the default) changes nothing.
    """
    if artifact.modality != "text" and not allow_vision_stretch:
        raise ValueError("LLM Judge in MVP is scoped strictly to text datasets (AG News).")
    if artifact.route_bucket is None:
        raise KeyError("artifact.route_bucket must be assigned before running LLM Judge.")
    if prompt_mode not in {"blind", "anchored"}:
        raise ValueError("prompt_mode must be 'blind' or 'anchored'.")
    if degraded_reference_policy not in {"noref", "human_queue"}:
        raise ValueError("degraded_reference_policy must be 'noref' or 'human_queue'.")

    n_train, buckets = artifact.n_train, np.asarray(artifact.route_bucket)
    if buckets.shape != (n_train,):
        raise ValueError("route_bucket must be train-local.")

    setup = _judge_setup(
        artifact,
        provider,
        model_id=model_id,
        prompt_mode=prompt_mode,
        llm_config=llm_config,
        prompt_template_override=prompt_template_override,
        max_reference_classes=max_reference_classes,
    )
    provider_cfg, model_id, temperature = setup.provider_cfg, setup.model_id, setup.temperature
    limiter = rate_limiter or TokenBucketRateLimiter(float(provider_cfg.get("max_rpm", 100000)))
    cache_db = cache_db or LLMCacheDB()

    texts, labels, hashes = setup.texts, setup.labels, setup.hashes
    ref_pool_status, reference_pool_degraded = setup.ref_pool_status, setup.reference_pool_degraded
    if reference_pool_degraded:
        warnings.warn(
            "Reference pool degraded: at least one class has no trusted Tier-1/Tier-2 medoid.",
            RuntimeWarning,
        )

    suggested = np.full(n_train, -1, dtype=np.int64)
    confidences = np.zeros(n_train, dtype=np.float32)
    rationales = [""] * n_train

    if reference_pool_degraded and degraded_reference_policy == "human_queue":
        updated_buckets = buckets.copy()
        updated_buckets[updated_buckets == "llm_judge"] = "human_queue"
        artifact.route_bucket = updated_buckets
        artifact.llm_suggested_label = suggested
        artifact.llm_confidence = confidences
        artifact.llm_rationale = rationales
        artifact.meta["llm_judge"] = {
            "provider": provider,
            "model_id": model_id,
            "prompt_mode": prompt_mode,
            "effective_prompt_mode": f"{prompt_mode}_human_queue",
            "reference_pool": ref_pool_status,
            "reference_pool_degraded": True,
            "degraded_reference_policy": degraded_reference_policy,
            "parse_errors": 0,
            "usage": {"calls": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0, "virtual_cost_usd": 0.0},
        }
        return artifact

    effective_prompt_mode, template, prompt_hash = setup.effective_prompt_mode, setup.template, setup.prompt_hash
    names = ', '.join(f'"{name}"' for name in artifact.class_names)
    to_index = {name.casefold(): index for index, name in enumerate(artifact.class_names)}
    active_client = client or (DeterministicMockLLMClient(artifact.class_names) if provider == "mock" else None)
    limit_refs = setup.limit_refs
    _references_for = setup.references_for

    calls = 0
    cache_hits = 0
    total_input_tokens = 0
    total_output_tokens = 0
    parse_errors = 0
    stopped_reason: Optional[str] = None
    not_judged = 0
    stop_exceptions = (stop_exception,) if stop_exception is not None else ()
    unjudged_text = ""

    for index in np.flatnonzero(buckets == "llm_judge"):
        if stopped_reason is not None:
            if cache_db.get(str(hashes[index]), _references_for(int(index))[1], model_id, effective_prompt_mode,
                            prompt_hash=prompt_hash) is None:
                not_judged += 1
                rationales[index] = unjudged_text
                continue
        sample_references, sample_medoids_hash = _references_for(int(index))
        cached = cache_db.get(
            str(hashes[index]), sample_medoids_hash, model_id, effective_prompt_mode, prompt_hash=prompt_hash
        )
        if cached is None:
            prompt = template.format(
                class_names=names,
                reference_block=sample_references,
                target_text=str(texts[index]).replace('"', "\\\""),
                given_label=artifact.class_names[int(labels[index])],
            )
            limiter.acquire()
            try:
                if active_client is not None:
                    raw, input_tokens, output_tokens = call_with_retry(
                        lambda p=prompt: active_client.complete(p, model_id=model_id)
                    )
                else:
                    raw, input_tokens, output_tokens = call_with_retry(
                        lambda p=prompt: _live_completion(provider, model_id, p, temperature=temperature)
                    )
            except stop_exceptions as stop:  # the provider cannot take more calls right now
                stopped_reason = str(getattr(stop, "reason", "stopped"))
                unjudged_text = _not_judged_text(stopped_reason)
                not_judged += 1
                rationales[index] = unjudged_text
                continue
            calls += 1
            total_input_tokens += int(input_tokens)
            total_output_tokens += int(output_tokens)
            label_opt, confidence, rationale = _parse_response(raw, artifact.class_names)
            if label_opt is None:
                parse_errors += 1
                lbl_for_cache = ""
            else:
                lbl_for_cache = label_opt
            cache_db.put(
                str(hashes[index]),
                sample_medoids_hash,
                model_id,
                effective_prompt_mode,
                prompt,
                raw,
                lbl_for_cache,
                confidence,
                rationale,
                input_tokens,
                output_tokens,
                prompt_hash=prompt_hash,
            )
        else:
            cache_hits += 1
            lbl_for_cache = str(cached["suggested_label"])
            confidence = float(cached["confidence"])
            rationale = str(cached["rationale"])
            if not lbl_for_cache or lbl_for_cache.casefold() not in to_index:
                parse_errors += 1

        suggested[index] = to_index.get(lbl_for_cache.casefold(), -1) if lbl_for_cache else -1
        confidences[index] = confidence
        rationales[index] = rationale
        if on_answer is not None:
            if cached is None:
                origin, answered_at = ("mock" if provider == "mock" else "live"), datetime.now(timezone.utc).isoformat()
            else:
                origin, answered_at = ("mock" if provider == "mock" else "cached"), str(cached.get("created_at") or "")
            on_answer(int(index), origin, lbl_for_cache, float(confidence), str(rationale), answered_at)

    virtual_cost = compute_virtual_cost_usd(total_input_tokens, total_output_tokens, provider_cfg)
    artifact.llm_suggested_label = suggested
    artifact.llm_confidence = confidences
    artifact.llm_rationale = rationales
    artifact.meta["llm_judge"] = {
        "provider": provider,
        "model_id": model_id,
        "prompt_mode": prompt_mode,
        "effective_prompt_mode": effective_prompt_mode,
        "prompt_hash": prompt_hash,
        "reference_pool": ref_pool_status,
        "reference_pool_degraded": reference_pool_degraded,
        "degraded_reference_policy": degraded_reference_policy,
        "parse_errors": parse_errors,
        "usage": {
            "calls": calls,
            "cache_hits": cache_hits,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "virtual_cost_usd": float(virtual_cost),
        },
    }
    if stopped_reason is not None:
        artifact.meta["llm_judge"]["stopped_reason"] = stopped_reason
        artifact.meta["llm_judge"]["not_judged"] = int(not_judged)
    if limit_refs:
        artifact.meta["llm_judge"]["reference_classes_per_prompt"] = int(max_reference_classes)
    return artifact


__all__ = [
    "ANCHORED_NOREF_PROMPT_TEMPLATE",
    "ANCHORED_PROMPT_TEMPLATE",
    "BLIND_NOREF_PROMPT_TEMPLATE",
    "BLIND_PROMPT_TEMPLATE",
    "DeterministicMockLLMClient",
    "PARSER_VERSION",
    "extract_clean_medoids",
    "plan_llm_judge",
    "prompt_hash_for",
    "prompt_template",
    "run_llm_judge",
]
