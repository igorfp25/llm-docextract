"""Tests for creating LLM clients from settings."""

from typing import Any

import anthropic
import pytest
from pydantic import SecretStr

from llm_docextract.config import Settings
from llm_docextract.exceptions import ConfigurationError
from llm_docextract.llm.factory import create_llm_client
from llm_docextract.llm.providers import anthropic_compatible
from llm_docextract.llm.providers.anthropic_compatible import AnthropicCompatibleClient
from llm_docextract.llm.providers.profiles import OLLAMA
from tests.helpers import pdf_document


def test_creates_a_local_ollama_client_by_default() -> None:
    with create_llm_client(Settings()) as client:
        assert isinstance(client, AnthropicCompatibleClient)
        assert client.provider == "ollama"
        assert client.model == OLLAMA.default_model


def test_maps_every_setting_to_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk_options: dict[str, Any] = {}
    render_scales: list[float] = []

    class FakeSDK:
        def __init__(self, **options: Any) -> None:
            sdk_options.update(options)

    def fake_render(content: bytes, *, scale: float) -> list[bytes]:
        render_scales.append(scale)
        raise RuntimeError("stop after rendering")

    monkeypatch.setattr(anthropic, "Anthropic", FakeSDK)
    monkeypatch.setattr(anthropic_compatible, "render_pdf_pages", fake_render)

    client = create_llm_client(
        Settings(
            provider="ollama",
            model="llama-test",
            base_url="https://ollama.example.test",
            api_key=SecretStr("key-123"),
            request_timeout=42,
            max_retries=5,
            pdf_render_scale=1.5,
        )
    )

    assert isinstance(client, AnthropicCompatibleClient)
    assert client.model == "llama-test"
    assert sdk_options == {
        "api_key": "key-123",
        "base_url": "https://ollama.example.test",
        "timeout": 42,
        "max_retries": 5,
    }
    with pytest.raises(RuntimeError, match="stop after rendering"):
        client.analyze_document(pdf_document(), "Extract.", max_tokens=10)
    assert render_scales == [1.5]


def test_anthropic_requires_a_model() -> None:
    settings = Settings(provider="anthropic", api_key=SecretStr("sk-test"))

    with pytest.raises(ConfigurationError, match="LLM_DOCEXTRACT_MODEL"):
        create_llm_client(settings)


def test_anthropic_requires_an_api_key() -> None:
    settings = Settings(provider="anthropic", model="claude-test")

    with pytest.raises(ConfigurationError, match="LLM_DOCEXTRACT_API_KEY"):
        create_llm_client(settings)


def test_settings_default_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_DOCEXTRACT_MODEL", "claude-test")
    monkeypatch.setenv("LLM_DOCEXTRACT_API_KEY", "sk-test")

    with create_llm_client() as client:
        assert isinstance(client, AnthropicCompatibleClient)
        assert client.provider == "anthropic"
