"""Create LLM clients from settings."""

from llm_docextract.config import ENV_PREFIX, Settings, get_settings
from llm_docextract.exceptions import ConfigurationError
from llm_docextract.llm.client import LLMClient
from llm_docextract.llm.providers.anthropic_compatible import AnthropicCompatibleClient
from llm_docextract.llm.providers.profiles import get_provider_profile


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Create the LLM client for the configured provider.

    Args:
        settings: Settings to use. When omitted, settings are loaded from the
            environment and the ``.env`` file.

    Returns:
        A client ready for use, ideally as a context manager.

    Raises:
        ConfigurationError: If the provider is unsupported, or the model or a
            required API key is missing.
    """
    if settings is None:
        settings = get_settings()

    profile = get_provider_profile(settings.provider)
    model = settings.model or profile.default_model

    if model is None:
        raise ConfigurationError(
            f"No model is configured for the {profile.name!r} provider. "
            f"Set {ENV_PREFIX}MODEL."
        )

    api_key = settings.api_key.get_secret_value() if settings.api_key else None

    return AnthropicCompatibleClient(
        profile=profile,
        model=model,
        api_key=api_key,
        base_url=settings.base_url,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
        pdf_render_scale=settings.pdf_render_scale,
    )
