"""Test doubles, document factories and canned model output shared by the tests."""

import io
import json
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Self

from PIL import Image
from pypdf import PdfWriter

from llm_docextract.documents.models import DocumentInput
from llm_docextract.llm.client import LLMResponse

# Minimal leading bytes that identify JPEG and WebP files.
JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00"
WEBP_BYTES = b"RIFF\x24\x00\x00\x00WEBPVP8 "


def make_pdf(
    pages: int = 1,
    *,
    password: str | None = None,
    width: float = 200,
    height: float = 300,
) -> bytes:
    """Build a PDF of blank pages in memory."""
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=width, height=height)

    if password is not None:
        writer.encrypt(user_password=password, owner_password=f"{password}-owner")

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_png(width: int = 4, height: int = 4) -> bytes:
    """Build a small white PNG image in memory."""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def pdf_document(pages: int = 1, *, filename: str = "invoice.pdf") -> DocumentInput:
    """Build a PDF `DocumentInput` with blank pages."""
    return DocumentInput(
        content=make_pdf(pages),
        filename=filename,
        mime_type="application/pdf",
    )


def png_document(filename: str = "scan.png") -> DocumentInput:
    """Build a PNG `DocumentInput`."""
    return DocumentInput(content=make_png(), filename=filename, mime_type="image/png")


def generic_output(**overrides: Any) -> str:
    """Return model output for a generic extraction, as JSON text."""
    payload: dict[str, Any] = {
        "document_type": "invoice",
        "summary": "An invoice for sparkling water.",
        "fields": [
            {
                "name": "invoice_number",
                "value": "INV-2026-001",
                "data_type": "string",
                "confidence": "high",
            },
            {
                "name": "total_amount",
                "value": 63.0,
                "data_type": "number",
                "confidence": "medium",
            },
        ],
    }
    payload.update(overrides)
    return json.dumps(payload)


def structured_output(
    data: Any,
    confidence: dict[str, str],
    **overrides: Any,
) -> str:
    """Return model output for a schema-guided extraction, as JSON text."""
    payload: dict[str, Any] = {
        "document_type": "invoice",
        "summary": "An invoice for sparkling water.",
        "data": data,
        "confidence": confidence,
    }
    payload.update(overrides)
    return json.dumps(payload)


def llm_response(text: str, **overrides: Any) -> LLMResponse:
    """Build an `LLMResponse` with realistic metadata."""
    values: dict[str, Any] = {
        "text": text,
        "provider": "fake",
        "model": "fake-model",
        "stop_reason": "end_turn",
        "input_tokens": 120,
        "output_tokens": 45,
        "request_id": "req_test",
    }
    values.update(overrides)
    return LLMResponse(**values)


@dataclass
class FakeLLMClient:
    """`LLMClient` double that returns queued outcomes and records every call.

    Each queued outcome is either the model's text, or an exception to raise.
    """

    outcomes: list[str | Exception] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    closed: bool = False

    def analyze_document(
        self,
        document: DocumentInput,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "document": document,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_tokens": max_tokens,
                "output_schema": output_schema,
            }
        )
        if not self.outcomes:
            raise AssertionError("FakeLLMClient received an unexpected call.")

        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return llm_response(outcome)

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
