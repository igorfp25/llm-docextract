"""Tests for provider profiles."""

from typing import Any, cast

import pytest

from llm_docextract.exceptions import ConfigurationError
from llm_docextract.llm.providers.profiles import (
    ANTHROPIC,
    OLLAMA,
    get_provider_profile,
)


@pytest.mark.parametrize("profile", [ANTHROPIC, OLLAMA], ids=lambda p: p.name)
def test_profiles_are_registered_by_name(profile: Any) -> None:
    assert get_provider_profile(profile.name) is profile


def test_unknown_providers_list_the_supported_ones() -> None:
    with pytest.raises(ConfigurationError, match="anthropic, ollama"):
        get_provider_profile("openai")


def test_anthropic_reads_pdfs_and_enforces_schemas() -> None:
    assert ANTHROPIC.default_base_url == "https://api.anthropic.com"
    assert ANTHROPIC.default_model is None
    assert ANTHROPIC.requires_api_key
    assert ANTHROPIC.placeholder_api_key is None
    assert ANTHROPIC.supports_native_pdf
    assert ANTHROPIC.supports_structured_outputs
    assert dict(ANTHROPIC.extra_request_params) == {}


def test_ollama_runs_locally_without_thinking_or_sampling() -> None:
    assert OLLAMA.default_base_url == "http://localhost:11434"
    assert OLLAMA.default_model
    assert not OLLAMA.requires_api_key
    assert OLLAMA.placeholder_api_key
    assert not OLLAMA.supports_native_pdf
    assert not OLLAMA.supports_structured_outputs
    assert dict(OLLAMA.extra_request_params) == {
        "thinking": {"type": "disabled"},
        "extra_body": {"temperature": 0.0},
    }


def test_request_parameters_cannot_be_changed() -> None:
    params = cast(dict[str, Any], OLLAMA.extra_request_params)

    with pytest.raises(TypeError):
        params["thinking"] = {"type": "enabled"}
