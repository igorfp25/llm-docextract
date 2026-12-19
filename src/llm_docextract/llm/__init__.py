"""LLM integration: the provider-neutral client contract and its factory."""

from llm_docextract.llm.client import LLMClient, LLMResponse
from llm_docextract.llm.factory import create_llm_client

__all__ = [
    "LLMClient",
    "LLMResponse",
    "create_llm_client",
]
