"""Tests for the command-line contract: JSON envelope, exit codes and logging."""

import json
import logging
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from llm_docextract import cli
from llm_docextract.config import Settings
from llm_docextract.exceptions import (
    LLMConnectionError,
    LLMRequestError,
    LLMResponseTruncatedError,
)
from tests.helpers import FakeLLMClient, generic_output, make_pdf, structured_output

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "total": {"type": "number"},
    },
    "required": ["invoice_number", "total"],
}


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLMClient:
    """Replace the provider client that the command creates."""
    fake = FakeLLMClient()

    def create_fake_client(settings: Settings) -> FakeLLMClient:
        return fake

    monkeypatch.setattr(cli, "create_llm_client", create_fake_client)
    return fake


@pytest.fixture
def document(tmp_path: Path) -> Path:
    path = tmp_path / "invoice.pdf"
    path.write_bytes(make_pdf())
    return path


@pytest.fixture
def schema_file(tmp_path: Path) -> Path:
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(SCHEMA), encoding="utf-8")
    return path


def run(capsys: pytest.CaptureFixture[str], *args: str | Path) -> tuple[int, Any]:
    """Run the command and return its exit code and parsed standard output."""
    exit_code = cli.main([str(arg) for arg in args])
    output = capsys.readouterr().out
    assert output.isascii()
    assert len(output.splitlines()) == 1
    return exit_code, json.loads(output)


def assert_error(envelope: Any, category: str, error_type: str) -> None:
    assert envelope["status"] == "error"
    assert envelope["error"]["category"] == category
    assert envelope["error"]["type"] == error_type


# --- Successful runs ---------------------------------------------------------


def test_generic_extraction_prints_the_result(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
) -> None:
    llm.outcomes.append(generic_output())

    exit_code, envelope = run(capsys, document)

    assert exit_code == cli.EXIT_SUCCESS
    assert envelope["status"] == "success"
    assert envelope["result"]["document_type"] == "invoice"
    assert envelope["result"]["fields"][0]["value"] == "INV-2026-001"
    assert "metadata" not in envelope["result"]
    assert envelope["metadata"]["provider"] == "fake"
    assert envelope["metadata"]["request_id"] == "req_test"
    assert cli.DEFAULT_GENERIC_INSTRUCTIONS in llm.calls[0]["prompt"]
    assert llm.closed


def test_schema_extraction_prints_data_and_confidence(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    schema_file: Path,
) -> None:
    llm.outcomes.append(
        structured_output(
            {"invoice_number": "INV-1", "total": 63.0},
            {"invoice_number": "high", "total": "medium"},
        )
    )

    exit_code, envelope = run(capsys, document, "--schema", schema_file)

    assert exit_code == cli.EXIT_SUCCESS
    assert envelope["result"]["data"] == {"invoice_number": "INV-1", "total": 63.0}
    assert envelope["result"]["confidence"] == {
        "invoice_number": "high",
        "total": "medium",
    }
    assert cli.DEFAULT_STRUCTURED_INSTRUCTIONS in llm.calls[0]["prompt"]
    assert llm.calls[0]["output_schema"]["properties"]["data"] == SCHEMA


def test_instructions_can_be_given_as_text(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
) -> None:
    llm.outcomes.append(generic_output())

    run(capsys, document, "--instructions", "Extract the IBAN.")

    assert "Extract the IBAN." in llm.calls[0]["prompt"]


def test_instructions_can_be_read_from_a_file_with_a_byte_order_mark(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    tmp_path: Path,
) -> None:
    instructions = tmp_path / "instructions.txt"
    instructions.write_text("Extrais le numéro de TVA.", encoding="utf-8-sig")
    llm.outcomes.append(generic_output())

    exit_code, _ = run(capsys, document, "--instructions-file", instructions)

    assert exit_code == cli.EXIT_SUCCESS
    assert (
        "<extraction_instructions>\nExtrais le numéro de TVA." in llm.calls[0]["prompt"]
    )


def test_settings_can_come_from_an_env_file(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "workflow.env"
    env_file.write_text("LLM_DOCEXTRACT_MAX_OUTPUT_TOKENS=99\n", encoding="utf-8")
    llm.outcomes.append(generic_output())

    run(capsys, document, "--env-file", env_file)

    assert llm.calls[0]["max_tokens"] == 99


def test_output_file_receives_the_same_envelope_in_utf8(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "result.json"
    llm.outcomes.append(generic_output(summary="Facture émise à Dubaï"))

    exit_code, envelope = run(capsys, document, "--output", output)

    assert exit_code == cli.EXIT_SUCCESS
    text = output.read_text(encoding="utf-8")
    assert "Facture émise à Dubaï" in text
    assert json.loads(text) == envelope


def test_output_file_also_receives_errors(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    output = tmp_path / "result.json"

    exit_code, envelope = run(capsys, tmp_path / "missing.pdf", "--output", output)

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert json.loads(output.read_text(encoding="utf-8")) == envelope


# --- Invalid arguments and documents (exit code 2) ---------------------------


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["invoice.pdf", "--unknown-option"],
        ["invoice.pdf", "--instructions", "a", "--instructions-file", "b.txt"],
    ],
    ids=["no-document", "unknown-option", "two-instruction-sources"],
)
def test_usage_errors_are_reported_as_json(
    capsys: pytest.CaptureFixture[str],
    args: list[str],
) -> None:
    exit_code, envelope = run(capsys, *args)

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert_error(envelope, "usage", "UsageError")
    assert envelope["error"]["retryable"] is False


def test_blank_instructions_are_rejected(
    capsys: pytest.CaptureFixture[str],
    document: Path,
) -> None:
    exit_code, envelope = run(capsys, document, "--instructions", "   ")

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert "cannot be empty" in envelope["error"]["message"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "was not found"),
        (b"{not json", "not valid JSON"),
        (b"[1, 2]", "must contain a JSON object"),
        (b"\xff\xfe{", "as UTF-8 text"),
    ],
    ids=["missing", "invalid-json", "not-an-object", "not-utf8"],
)
def test_unreadable_schema_files_are_usage_errors(
    capsys: pytest.CaptureFixture[str],
    document: Path,
    tmp_path: Path,
    content: bytes | None,
    message: str,
) -> None:
    schema = tmp_path / "schema.json"
    if content is not None:
        schema.write_bytes(content)

    exit_code, envelope = run(capsys, document, "--schema", schema)

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert_error(envelope, "usage", "UsageError")
    assert message in envelope["error"]["message"]


def test_missing_instructions_file_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
    document: Path,
    tmp_path: Path,
) -> None:
    exit_code, envelope = run(
        capsys, document, "--instructions-file", tmp_path / "missing.txt"
    )

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert "instructions file was not found" in envelope["error"]["message"]


def test_missing_env_file_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
    document: Path,
    tmp_path: Path,
) -> None:
    exit_code, envelope = run(capsys, document, "--env-file", tmp_path / "none.env")

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert "environment file was not found" in envelope["error"]["message"]


def test_missing_output_directory_is_detected_before_calling_the_provider(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "missing-folder" / "result.json"

    exit_code, envelope = run(capsys, document, "--output", output)

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert "output directory does not exist" in envelope["error"]["message"]
    assert llm.calls == []


def test_output_write_failures_are_reported_on_stdout(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def deny(self: Path, *args: Any, **kwargs: Any) -> int:
        raise PermissionError("read-only")

    llm.outcomes.append(generic_output())
    monkeypatch.setattr(Path, "write_text", deny)

    exit_code, envelope = run(capsys, document, "--output", tmp_path / "result.json")

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert "Could not write the output file" in envelope["error"]["message"]


@pytest.mark.parametrize(
    ("filename", "content", "error_type"),
    [
        ("missing.pdf", None, "DocumentNotFoundError"),
        ("notes.txt", b"hello", "UnsupportedDocumentError"),
        ("fake.pdf", b"not a pdf", "UnsupportedDocumentError"),
        ("locked.pdf", make_pdf(password="secret"), "DocumentProcessingError"),
    ],
)
def test_unusable_documents_are_document_errors(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    tmp_path: Path,
    filename: str,
    content: bytes | None,
    error_type: str,
) -> None:
    path = tmp_path / filename
    if content is not None:
        path.write_bytes(content)

    exit_code, envelope = run(capsys, path)

    assert exit_code == cli.EXIT_INVALID_INPUT
    assert_error(envelope, "document", error_type)
    assert llm.calls == []


# --- Configuration, provider and model output errors ------------------------


def test_invalid_settings_are_configuration_errors(
    capsys: pytest.CaptureFixture[str],
    document: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_RETRIES", "-1")

    exit_code, envelope = run(capsys, document)

    assert exit_code == cli.EXIT_CONFIGURATION_ERROR
    assert_error(envelope, "configuration", "ConfigurationError")
    assert "LLM_DOCEXTRACT_MAX_RETRIES" in envelope["error"]["message"]


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array"},
        {"type": "object", "properties": {"total": {"$ref": "#/$defs/Money"}}},
        {
            "type": "object",
            "properties": {"total": {"$ref": "https://example.test/money.json"}},
        },
    ],
    ids=["not-an-object", "missing-definition", "remote-reference"],
)
def test_invalid_schemas_are_configuration_errors(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    tmp_path: Path,
    schema: dict[str, Any],
) -> None:
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    exit_code, envelope = run(capsys, document, "--schema", schema_path)

    assert exit_code == cli.EXIT_CONFIGURATION_ERROR
    assert_error(envelope, "configuration", "ConfigurationError")
    assert llm.calls == []


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (LLMConnectionError("Could not connect."), True),
        (LLMRequestError("Rejected with status 400.", status_code=400), False),
        (LLMRequestError("Rejected with status 529.", status_code=529), True),
    ],
)
def test_provider_errors_report_whether_to_retry(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    error: Exception,
    retryable: bool,
) -> None:
    llm.outcomes.append(error)

    exit_code, envelope = run(capsys, document)

    assert exit_code == cli.EXIT_PROVIDER_ERROR
    assert_error(envelope, "provider", type(error).__name__)
    assert envelope["error"]["retryable"] is retryable
    assert envelope["error"]["message"] == str(error)
    assert llm.closed


@pytest.mark.parametrize(
    ("outcome", "error_type"),
    [
        ("The document is an invoice.", "ExtractionResponseError"),
        (generic_output(fields="none"), "ExtractionValidationError"),
        (LLMResponseTruncatedError("Cut off."), "LLMResponseTruncatedError"),
    ],
)
def test_unusable_model_output_is_a_model_output_error(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    outcome: str | Exception,
    error_type: str,
) -> None:
    llm.outcomes.append(outcome)

    exit_code, envelope = run(capsys, document)

    assert exit_code == cli.EXIT_MODEL_OUTPUT_ERROR
    assert_error(envelope, "model_output", error_type)


def test_unexpected_errors_hide_details_from_stdout(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
) -> None:
    llm.outcomes.append(RuntimeError("internal detail 42"))

    exit_code = cli.main([str(document)])

    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert exit_code == cli.EXIT_UNEXPECTED_ERROR
    assert_error(envelope, "internal", "RuntimeError")
    assert "internal detail 42" not in captured.out
    assert "internal detail 42" in captured.err
    assert "Traceback" in captured.err


# --- Logging and process behaviour -------------------------------------------


def test_logs_go_to_stderr_at_the_configured_level(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_LOG_LEVEL", "info")
    llm.outcomes.append(generic_output())

    cli.main([str(document)])

    captured = capsys.readouterr()
    assert "LLM request completed" in captured.err
    assert "INV-2026-001" not in captured.err
    assert json.loads(captured.out)["status"] == "success"


def test_logging_configuration_is_restored_after_a_run(
    capsys: pytest.CaptureFixture[str],
    llm: FakeLLMClient,
    document: Path,
) -> None:
    package_logger = logging.getLogger("llm_docextract")
    handlers = list(package_logger.handlers)
    level = package_logger.level
    llm.outcomes.append(generic_output())

    cli.main([str(document)])

    assert package_logger.handlers == handlers
    assert package_logger.level == level


def test_version_option_prints_the_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])

    assert exc_info.value.code == 0
    assert capsys.readouterr().out.startswith("llm-docextract ")


def test_module_can_be_run_with_python_m(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "argv", ["llm-docextract", str(tmp_path / "missing.pdf")])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("llm_docextract", run_name="__main__")

    assert exc_info.value.code == cli.EXIT_INVALID_INPUT
    assert json.loads(capsys.readouterr().out)["status"] == "error"
