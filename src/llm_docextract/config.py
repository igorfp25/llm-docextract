"""Configuration loaded from environment variables and an optional ``.env`` file.

Every variable uses the ``LLM_DOCEXTRACT_`` prefix, so the settings cannot
collide with the environment of the application or workflow runner that
invokes this package.

Precedence, highest first:
    1. Values passed explicitly to ``Settings(...)``
    2. Environment variables
    3. The ``.env`` file
    4. The defaults below

Secrets have no defaults. Provide them through the environment or through a
``.env`` file that is never committed to version control.
"""

from functools import lru_cache
from pathlib import Path
from typing import Final, Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from llm_docextract.exceptions import ConfigurationError

ENV_PREFIX: Final = "LLM_DOCEXTRACT_"

type ProviderName = Literal["anthropic", "ollama"]
type LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_BYTES_PER_MB: Final = 1024 * 1024


class Settings(BaseSettings):
    """Settings for the LLM provider, document limits and command-line logging."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM provider --------------------------------------------------------
    provider: ProviderName = "ollama"
    # Required for Anthropic. Ollama falls back to its provider default model.
    model: str | None = None
    # Leave unset to use the provider's default endpoint.
    base_url: str | None = None
    # Required for Anthropic and for Ollama's hosted API; unused by local Ollama.
    api_key: SecretStr | None = None
    request_timeout: float = Field(default=300.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    # Includes thinking: current Claude models think before answering, and the
    # thinking tokens count toward this limit.
    max_output_tokens: int = Field(default=16000, gt=0)

    # --- Document limits -----------------------------------------------------
    max_document_size_mb: int = Field(default=20, gt=0)
    max_pdf_pages: int = Field(default=50, gt=0)
    # Zoom factor for rendering PDF pages to images; 1.0 is 72 DPI.
    pdf_render_scale: float = Field(default=2.0, gt=0, le=4)

    # --- Command-line interface ----------------------------------------------
    # The library itself never configures logging; only the CLI applies this.
    log_level: LogLevel = "WARNING"

    @field_validator("model", "base_url", mode="before")
    @classmethod
    def _empty_string_means_unset(cls, value: object) -> object:
        """Treat ``KEY=`` lines in a ``.env`` file as not configured."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        """Accept log levels in any letter case, such as ``info``."""
        return value.strip().upper() if isinstance(value, str) else value

    @property
    def has_api_key(self) -> bool:
        """Return whether a non-empty API key is configured."""
        return self.api_key is not None and bool(self.api_key.get_secret_value())

    @property
    def max_document_size_bytes(self) -> int:
        """Return the maximum document size in bytes."""
        return self.max_document_size_mb * _BYTES_PER_MB


def load_settings(env_file: str | Path | None = ".env") -> Settings:
    """Load settings from the environment and an optional ``.env`` file.

    Args:
        env_file: Path of the ``.env`` file to read. A missing file is ignored.
            Pass ``None`` to read environment variables only.

    Returns:
        The validated settings.

    Raises:
        ConfigurationError: If a configured value is invalid, or the ``.env``
            file cannot be read as UTF-8 text. The message names the
            environment variables at fault but never echoes their values.
    """
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        problems = "; ".join(
            f"{ENV_PREFIX}{'.'.join(str(part) for part in error['loc']).upper()}: "
            f"{error['msg']}"
            for error in exc.errors()
        )
        raise ConfigurationError(f"Invalid configuration: {problems}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        # Windows PowerShell 5.1, for example, writes UTF-16 files by default.
        raise ConfigurationError(
            f"Could not read the settings file as UTF-8 text: {env_file}"
        ) from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return settings loaded once per process from the environment and ``.env``."""
    return load_settings()
