"""Tests for loading and validating settings."""

from pathlib import Path

import pytest

from llm_docextract.config import Settings, get_settings, load_settings
from llm_docextract.exceptions import ConfigurationError


def write_env(path: Path, *lines: str) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_defaults_apply_when_nothing_is_configured() -> None:
    settings = load_settings()

    assert settings.provider == "ollama"
    assert settings.model is None
    assert settings.base_url is None
    assert settings.api_key is None
    assert not settings.has_api_key
    assert settings.request_timeout == 300
    assert settings.max_retries == 3
    assert settings.max_output_tokens == 16000
    assert settings.max_document_size_mb == 20
    assert settings.max_pdf_pages == 50
    assert settings.pdf_render_scale == 2.0
    assert settings.log_level == "WARNING"


def test_values_load_from_the_given_env_file(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path / "custom.env",
        "LLM_DOCEXTRACT_PROVIDER=anthropic",
        "LLM_DOCEXTRACT_MODEL=claude-test",
        "LLM_DOCEXTRACT_MAX_PDF_PAGES=10",
    )

    settings = load_settings(env_file)

    assert settings.provider == "anthropic"
    assert settings.model == "claude-test"
    assert settings.max_pdf_pages == 10


def test_env_file_in_working_directory_is_read_by_default(tmp_path: Path) -> None:
    # The isolation fixture makes tmp_path the working directory.
    write_env(tmp_path / ".env", "LLM_DOCEXTRACT_MODEL=from-dot-env")

    assert load_settings().model == "from-dot-env"
    assert Settings().model == "from-dot-env"


def test_env_file_can_be_disabled(tmp_path: Path) -> None:
    write_env(tmp_path / ".env", "LLM_DOCEXTRACT_MODEL=from-dot-env")

    assert load_settings(None).model is None


def test_missing_env_file_is_ignored(tmp_path: Path) -> None:
    assert load_settings(tmp_path / "missing.env").provider == "ollama"


def test_env_file_with_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    # Some Windows tools save UTF-8 with a byte-order mark.
    env_file = tmp_path / "custom.env"
    env_file.write_text("LLM_DOCEXTRACT_PROVIDER=anthropic\n", encoding="utf-8-sig")

    assert load_settings(env_file).provider == "anthropic"


def test_env_file_that_is_not_utf8_is_a_configuration_error(tmp_path: Path) -> None:
    # Windows PowerShell 5.1 writes UTF-16 with > and Out-File by default.
    env_file = tmp_path / "custom.env"
    env_file.write_text("LLM_DOCEXTRACT_PROVIDER=anthropic\n", encoding="utf-16")

    with pytest.raises(ConfigurationError, match="as UTF-8 text") as exc_info:
        load_settings(env_file)

    assert str(env_file) in str(exc_info.value)


def test_environment_variables_override_the_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = write_env(tmp_path / "custom.env", "LLM_DOCEXTRACT_MODEL=from-file")
    monkeypatch.setenv("LLM_DOCEXTRACT_MODEL", "from-environment")

    assert load_settings(env_file).model == "from-environment"


def test_explicit_values_override_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_RETRIES", "7")

    assert Settings(max_retries=1).max_retries == 1


def test_unprefixed_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    # Common names in a host environment must neither change nor break settings.
    monkeypatch.setenv("LOG_LEVEL", "verbose")
    monkeypatch.setenv("ENVIRONMENT", "local")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("MAX_RETRIES", "not-a-number")

    settings = load_settings()

    assert settings.provider == "ollama"
    assert settings.log_level == "WARNING"
    assert settings.max_retries == 3


def test_variable_names_are_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("llm_docextract_provider", "anthropic")

    assert load_settings().provider == "anthropic"


@pytest.mark.parametrize("value", ["info", "Info", " INFO "])
def test_log_level_accepts_any_letter_case(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_LOG_LEVEL", value)

    assert load_settings().log_level == "INFO"


def test_empty_values_mean_not_configured(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path / "custom.env",
        "LLM_DOCEXTRACT_MODEL=",
        "LLM_DOCEXTRACT_BASE_URL=  ",
        "LLM_DOCEXTRACT_API_KEY=",
    )

    settings = load_settings(env_file)

    assert settings.model is None
    assert settings.base_url is None
    assert not settings.has_api_key


def test_api_key_is_kept_out_of_repr_and_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_API_KEY", "sk-test-secret")

    settings = load_settings()

    assert settings.has_api_key
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "sk-test-secret"
    assert "sk-test-secret" not in repr(settings)
    assert "sk-test-secret" not in str(settings)


def test_max_document_size_is_available_in_bytes() -> None:
    assert Settings(max_document_size_mb=2).max_document_size_bytes == 2 * 1024 * 1024


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("LLM_DOCEXTRACT_PROVIDER", "openai"),
        ("LLM_DOCEXTRACT_REQUEST_TIMEOUT", "0"),
        ("LLM_DOCEXTRACT_MAX_RETRIES", "-1"),
        ("LLM_DOCEXTRACT_MAX_OUTPUT_TOKENS", "0"),
        ("LLM_DOCEXTRACT_MAX_DOCUMENT_SIZE_MB", "0"),
        ("LLM_DOCEXTRACT_MAX_PDF_PAGES", "ten"),
        ("LLM_DOCEXTRACT_PDF_RENDER_SCALE", "8"),
        ("LLM_DOCEXTRACT_LOG_LEVEL", "verbose"),
    ],
)
def test_invalid_values_name_the_variable(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ConfigurationError, match=variable):
        load_settings()


def test_invalid_values_are_not_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_RETRIES", "s3cr3t-value")

    with pytest.raises(ConfigurationError) as exc_info:
        load_settings()

    assert "s3cr3t-value" not in str(exc_info.value)


def test_all_invalid_values_are_reported_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_RETRIES", "-1")
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_PDF_PAGES", "0")

    with pytest.raises(ConfigurationError) as exc_info:
        load_settings()

    assert "LLM_DOCEXTRACT_MAX_RETRIES" in str(exc_info.value)
    assert "LLM_DOCEXTRACT_MAX_PDF_PAGES" in str(exc_info.value)


def test_environment_can_override_an_invalid_env_file_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = write_env(tmp_path / "custom.env", "LLM_DOCEXTRACT_MAX_RETRIES=-1")
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_RETRIES", "2")

    assert load_settings(env_file).max_retries == 2


def test_get_settings_loads_once_per_process() -> None:
    first = get_settings()

    assert get_settings() is first

    get_settings.cache_clear()
    assert get_settings() is not first
