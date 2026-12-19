"""Tests for the extraction service."""

from typing import Any

import pytest
from pydantic import BaseModel

from llm_docextract.config import Settings
from llm_docextract.documents.models import DocumentInput
from llm_docextract.exceptions import (
    ConfigurationError,
    DocumentLimitError,
    ExtractionResponseError,
    LLMRequestError,
)
from llm_docextract.extraction.models import ExtractionConfidence, ExtractionRequest
from llm_docextract.extraction.service import ExtractionService
from llm_docextract.guardrails import DOCUMENT_EXTRACTION_SYSTEM_PROMPT
from tests.helpers import (
    FakeLLMClient,
    generic_output,
    make_pdf,
    pdf_document,
    structured_output,
)

CONFIDENCE = {"invoice_number": "high", "total": "medium"}


class Invoice(BaseModel):
    invoice_number: str | None
    total: float | None


@pytest.fixture
def settings() -> Settings:
    return Settings(max_output_tokens=1234, max_pdf_pages=5, max_document_size_mb=1)


def make_request(document: DocumentInput | None = None) -> ExtractionRequest:
    return ExtractionRequest(
        document=document or pdf_document(),
        instructions="Extract the invoice number and the total.",
    )


def test_extract_returns_the_validated_result_with_metadata(settings: Settings) -> None:
    llm = FakeLLMClient([generic_output()])

    result = ExtractionService(llm, settings=settings).extract(make_request())

    assert result.document_type == "invoice"
    assert result.fields[0].value == "INV-2026-001"
    assert result.metadata.provider == "fake"
    assert result.metadata.model == "fake-model"
    assert result.metadata.stop_reason == "end_turn"
    assert result.metadata.input_tokens == 120
    assert result.metadata.output_tokens == 45
    assert result.metadata.request_id == "req_test"
    assert result.metadata.duration_ms >= 0


def test_extract_sends_the_document_with_trusted_instructions(
    settings: Settings,
) -> None:
    llm = FakeLLMClient([generic_output()])
    request = make_request()

    ExtractionService(llm, settings=settings).extract(request)

    [call] = llm.calls
    assert call["document"] is request.document
    assert call["system_prompt"] == DOCUMENT_EXTRACTION_SYSTEM_PROMPT
    assert call["max_tokens"] == 1234
    assert call["output_schema"] is None
    assert "Extract the invoice number and the total." in call["prompt"]


def test_extract_structured_returns_model_instances(settings: Settings) -> None:
    llm = FakeLLMClient(
        [structured_output({"invoice_number": "INV-1", "total": 63}, CONFIDENCE)]
    )

    result = ExtractionService(llm, settings=settings).extract_structured(
        make_request(), Invoice
    )

    assert result.data == Invoice(invoice_number="INV-1", total=63.0)
    assert result.confidence["total"] is ExtractionConfidence.MEDIUM
    assert result.metadata.request_id == "req_test"

    [call] = llm.calls
    envelope = call["output_schema"]
    assert envelope["required"] == ["document_type", "summary", "data", "confidence"]
    assert envelope["properties"]["data"]["title"] == "Invoice"


def test_extract_structured_accepts_a_json_schema(settings: Settings) -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "invoice_number": {"type": "string"},
            "total": {"type": "number"},
        },
        "required": ["invoice_number", "total"],
    }
    llm = FakeLLMClient(
        [structured_output({"invoice_number": "INV-1", "total": 63.5}, CONFIDENCE)]
    )

    result = ExtractionService(llm, settings=settings).extract_structured(
        make_request(), schema
    )

    assert result.data == {"invoice_number": "INV-1", "total": 63.5}


def test_invalid_schemas_are_rejected_before_calling_the_provider(
    settings: Settings,
) -> None:
    llm = FakeLLMClient()

    with pytest.raises(ConfigurationError):
        ExtractionService(llm, settings=settings).extract_structured(
            make_request(), {"type": "array"}
        )

    assert llm.calls == []


@pytest.mark.parametrize(
    "document",
    [
        pdf_document(pages=6),
        DocumentInput(
            content=make_pdf() + bytes(1024 * 1024),
            filename="large.pdf",
            mime_type="application/pdf",
        ),
    ],
    ids=["too-many-pages", "too-large"],
)
def test_document_limits_are_enforced_before_calling_the_provider(
    settings: Settings,
    document: DocumentInput,
) -> None:
    llm = FakeLLMClient()

    with pytest.raises(DocumentLimitError):
        ExtractionService(llm, settings=settings).extract(make_request(document))

    assert llm.calls == []


def test_provider_errors_propagate_unchanged(settings: Settings) -> None:
    error = LLMRequestError("Rejected.", status_code=400)
    llm = FakeLLMClient([error])

    with pytest.raises(LLMRequestError) as exc_info:
        ExtractionService(llm, settings=settings).extract(make_request())

    assert exc_info.value is error


def test_invalid_model_output_keeps_the_raw_response(settings: Settings) -> None:
    llm = FakeLLMClient(["I could not find an invoice."])

    with pytest.raises(ExtractionResponseError) as exc_info:
        ExtractionService(llm, settings=settings).extract(make_request())

    assert exc_info.value.raw_response == "I could not find an invoice."


def test_settings_default_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DOCEXTRACT_MAX_OUTPUT_TOKENS", "321")
    llm = FakeLLMClient([generic_output()])

    ExtractionService(llm).extract(make_request())

    assert llm.calls[0]["max_tokens"] == 321


def test_the_caller_keeps_ownership_of_the_client(settings: Settings) -> None:
    llm = FakeLLMClient([generic_output()])

    ExtractionService(llm, settings=settings).extract(make_request())

    assert not llm.closed
