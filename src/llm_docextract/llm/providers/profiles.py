"""Capabilities and defaults of the providers reached through the Messages API.

Provider differences are data, not branches in the adapter: supporting another
Anthropic-compatible server means adding a profile here.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

from llm_docextract.config import ProviderName
from llm_docextract.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """Static description of an Anthropic-compatible provider.

    Attributes:
        name: Provider name, as used in the settings.
        default_base_url: Endpoint used when no base URL is configured. It is
            always passed to the SDK, so an ``ANTHROPIC_BASE_URL`` variable in
            the host environment cannot redirect requests.
        default_model: Model used when none is configured. ``None`` makes the
            model setting mandatory.
        requires_api_key: Whether requests fail without a real API key.
        placeholder_api_key: Key sent when none is configured, for servers that
            ignore it but whose SDK requires one.
        supports_native_pdf: Whether PDFs can be sent as document blocks. If
            not, each page is rendered and sent as an image.
        supports_structured_outputs: Whether ``output_config.format`` is
            honoured, which guarantees schema-valid JSON.
        extra_request_params: Additional parameters sent with every request.
    """

    name: ProviderName
    default_base_url: str
    default_model: str | None
    requires_api_key: bool
    placeholder_api_key: str | None
    supports_native_pdf: bool
    supports_structured_outputs: bool
    extra_request_params: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )


# No sampling parameters: current Claude models reject temperature, top_p and
# top_k.
ANTHROPIC: Final = ProviderProfile(
    name="anthropic",
    default_base_url="https://api.anthropic.com",
    default_model=None,
    requires_api_key=True,
    placeholder_api_key=None,
    supports_native_pdf=True,
    supports_structured_outputs=True,
)

# Ollama's Anthropic-compatible endpoint accepts images but not PDF document
# blocks, and ignores structured-output requests.
OLLAMA: Final = ProviderProfile(
    name="ollama",
    default_base_url="http://localhost:11434",
    default_model="qwen3.5:4b",
    requires_api_key=False,
    placeholder_api_key="ollama",
    supports_native_pdf=False,
    supports_structured_outputs=False,
    # Models that think by default would otherwise spend the token budget on
    # thinking blocks and may return no final text. Temperature 0 makes the
    # model give its most likely answer: the sampling defaults of local models
    # suit chat, and in live tests they made a small model invent invoice lines.
    # The SDK has no temperature argument, so it goes in the request body.
    extra_request_params=MappingProxyType(
        {"thinking": {"type": "disabled"}, "extra_body": {"temperature": 0.0}}
    ),
)

PROVIDER_PROFILES: Final[Mapping[str, ProviderProfile]] = MappingProxyType(
    {profile.name: profile for profile in (ANTHROPIC, OLLAMA)}
)


def get_provider_profile(name: str) -> ProviderProfile:
    """Return the profile for a provider name.

    Raises:
        ConfigurationError: If the provider is not supported.
    """
    try:
        return PROVIDER_PROFILES[name]
    except KeyError:
        supported = ", ".join(sorted(PROVIDER_PROFILES))
        raise ConfigurationError(
            f"Unsupported LLM provider {name!r}. Supported providers: {supported}."
        ) from None
