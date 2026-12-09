"""Backward-compatible import path for the Phase 4 text LLM judge."""

from datadoctor.router.llm_judge import (
    ANCHORED_NOREF_PROMPT_TEMPLATE,
    ANCHORED_PROMPT_TEMPLATE,
    BLIND_NOREF_PROMPT_TEMPLATE,
    BLIND_PROMPT_TEMPLATE,
    DeterministicMockLLMClient,
    PARSER_VERSION,
    extract_clean_medoids,
    run_llm_judge,
)

__all__ = [
    "ANCHORED_NOREF_PROMPT_TEMPLATE",
    "ANCHORED_PROMPT_TEMPLATE",
    "BLIND_NOREF_PROMPT_TEMPLATE",
    "BLIND_PROMPT_TEMPLATE",
    "DeterministicMockLLMClient",
    "PARSER_VERSION",
    "extract_clean_medoids",
    "run_llm_judge",
]
