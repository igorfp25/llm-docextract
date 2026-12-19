"""End-to-end tests through the command, the service and the real Anthropic SDK.

Only the HTTP transport is replaced, so these tests check the exact requests that
each provider receives, and how real SDK responses and errors are handled.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from llm_docextract import cli
from llm_docextract.guardrails import DOCUMENT_EXTRACTION_SYSTEM_PROMPT
from tests.helpers import generic_output, make_pdf, structured_output

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "total": {"type": "number", "minimum": 0},
    },
    "required": ["invoice_number", "total"],
}


@dataclass
class FakeProviderServer:
    """Answers Messages API requests with queued replies and records them."""

    replies: list[httpx2.Response | Exception] = field(default_factory=list)
    requests: list[httpx2.Request] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def reply_with(self, text: str, *, stop_reason: str = "end_turn") -> None:
        self.replies.append(
            httpx2.Response(
                200,
                headers={"request-id": "req_wire"},
                json={
                    "id": "msg_wire",
                    "type": "message",
                    "role": "assistant",
                    "model": "served-model",
                    "content": [{"type": "text", "text": text}],
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1500, "output_tokens": 80},
                },
            )
        )

    def fail_with(self, status_code: int, message: str) -> None:
        self.replies.append(
            httpx2.Response(
                status_code,
                json={"type": "error", "error": {"type": "error", "message": message}},
            )
        )

    @property
    def body(self) -> Any:
        """The JSON body of the only request received."""
        [request] = self.requests
        return json.loads(request.content)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeProviderServer:
    fake = FakeProviderServer()
    real_constructor = anthropic.Anthropic

    def with_fake_transport(**options: Any) -> anthropic.Anthropic:
        transport = httpx2.MockTransport(fake.handle)
        return real_constructor(
            **options, http_client=httpx2.Client(transport=transport)
        )

    monkeypatch.setattr(anthropic, "Anthropic", with_fake_transport)
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_RETRIES", "0")
    return fake


@pytest.fixture
def anthropic_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_DOCEXTRACT_MODEL", "claude-test")
    monkeypatch.setenv("LLM_DOCEXTRACT_API_KEY", "sk-test-key")


def write_pdf(tmp_path: Path, pages: int = 1) -> Path:
    path = tmp_path / "invoice.pdf"
    path.write_bytes(make_pdf(pages))
    return path


def run(capsys: pytest.CaptureFixture[str], *args: str | Path) -> tuple[int, Any]:
    exit_code = cli.main([str(arg) for arg in args])
    return exit_code, json.loads(capsys.readouterr().out)


@pytest.mark.usefixtures("anthropic_settings")
def test_anthropic_receives_the_pdf_and_enforces_the_schema(
    capsys: pytest.CaptureFixture[str],
    server: FakeProviderServer,
    tmp_path: Path,
) -> None:
    schema_file = tmp_path / "schema.json"
    schema_file.write_text(json.dumps(SCHEMA), encoding="utf-8")
    server.reply_with(
        structured_output(
            {"invoice_number": "INV-2026-001", "total": 63.0},
            {"invoice_number": "high", "total": "high"},
        )
    )

    exit_code, envelope = run(capsys, write_pdf(tmp_path), "--schema", schema_file)

    assert exit_code == cli.EXIT_SUCCESS
    assert envelope["result"]["data"] == {
        "invoice_number": "INV-2026-001",
        "total": 63.0,
    }
    assert envelope["metadata"]["model"] == "served-model"
    assert envelope["metadata"]["request_id"] == "req_wire"
    assert envelope["metadata"]["input_tokens"] == 1500

    [request] = server.requests
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert "sk-test-key" in request.headers.get(
        "authorization", ""
    ) + request.headers.get("x-api-key", "")

    body = server.body
    assert body["model"] == "claude-test"
    assert body["max_tokens"] == 16000
    assert body["system"] == DOCUMENT_EXTRACTION_SYSTEM_PROMPT
    content = body["messages"][0]["content"]
    assert [block["type"] for block in content] == ["document", "text"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in body
    assert "temperature" not in body


def test_ollama_receives_page_images_and_a_prompt_only_schema(
    capsys: pytest.CaptureFixture[str],
    server: FakeProviderServer,
    tmp_path: Path,
) -> None:
    server.reply_with(generic_output())

    exit_code, envelope = run(capsys, write_pdf(tmp_path, pages=2))

    assert exit_code == cli.EXIT_SUCCESS
    assert envelope["result"]["fields"][1]["value"] == 63.0

    [request] = server.requests
    assert str(request.url) == "http://localhost:11434/v1/messages"

    body = server.body
    assert body["model"] == "qwen3.5:4b"
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] == 0.0
    assert "output_config" not in body
    content = body["messages"][0]["content"]
    assert [block["type"] for block in content] == [
        "text",
        "image",
        "text",
        "image",
        "text",
    ]


def test_provider_failures_report_the_status_and_retry_hint(
    capsys: pytest.CaptureFixture[str],
    server: FakeProviderServer,
    tmp_path: Path,
) -> None:
    server.fail_with(503, "Service overloaded.")

    exit_code, envelope = run(capsys, write_pdf(tmp_path))

    assert exit_code == cli.EXIT_PROVIDER_ERROR
    assert envelope["error"]["type"] == "LLMRequestError"
    assert "status 503: Service overloaded." in envelope["error"]["message"]
    assert envelope["error"]["retryable"] is True


def test_unreachable_providers_are_retryable(
    capsys: pytest.CaptureFixture[str],
    server: FakeProviderServer,
    tmp_path: Path,
) -> None:
    server.replies.append(httpx2.ConnectError("Connection refused"))

    exit_code, envelope = run(capsys, write_pdf(tmp_path))

    assert exit_code == cli.EXIT_PROVIDER_ERROR
    assert envelope["error"]["type"] == "LLMConnectionError"
    assert envelope["error"]["retryable"] is True


@pytest.mark.usefixtures("anthropic_settings")
def test_truncated_answers_are_model_output_errors(
    capsys: pytest.CaptureFixture[str],
    server: FakeProviderServer,
    tmp_path: Path,
) -> None:
    server.reply_with('{"document_type": "inv', stop_reason="max_tokens")

    exit_code, envelope = run(capsys, write_pdf(tmp_path))

    assert exit_code == cli.EXIT_MODEL_OUTPUT_ERROR
    assert envelope["error"]["type"] == "LLMResponseTruncatedError"
