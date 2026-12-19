"""Security guardrails for processing untrusted documents with an LLM."""

from llm_docextract.guardrails.prompt_injection import (
    DOCUMENT_EXTRACTION_SYSTEM_PROMPT,
)

__all__ = ["DOCUMENT_EXTRACTION_SYSTEM_PROMPT"]
