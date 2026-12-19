"""Tests for parsing and validating model output."""

import json
from typing import Any

import pytest
from pydantic import BaseModel

from llm_docextract.exceptions import (
    ExtractionResponseError,
    ExtractionValidationError,
)
from llm_docextract.extraction.models import ExtractionConfidence
from llm_docextract.extraction.parser import (
    parse_generic_response,
    parse_structured_response,
)
from llm_docextract.extraction.schemas import resolve_output_schema
from tests.helpers import generic_output, structured_output

INVOICE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": ["string", "null"]},
        "total": {"type": ["number", "null"], "minimum": 0},
    },
    "required": ["invoice_number", "total"],
}
CONFIDENCE = {"invoice_number": "high", "total": "medium"}


class Invoice(BaseModel):
    invoice_number: str | None
    total: float | None


def parse_invoice(raw_response: str, output_schema: Any = Invoice) -> Any:
    return parse_structured_response(
        raw_response,
        output_schema=output_schema,
        data_schema=resolve_output_schema(output_schema),
    )


# --- Generic responses -------------------------------------------------------


def test_parses_a_generic_response() -> None:
    payload = parse_generic_response(generic_output())

    assert payload.document_type == "invoice"
    assert [field.name for field in payload.fields] == [
        "invoice_number",
        "total_amount",
    ]
    assert payload.fields[1].value == 63.0
    assert payload.fields[1].confidence is ExtractionConfidence.MEDIUM


def test_accepts_an_empty_field_list() -> None:
    assert parse_generic_response(generic_output(fields=[])).fields == []


@pytest.mark.parametrize(
    "template",
    ["```json\n{}\n```", "```\n{}\n```", "```JSON\r\n{}\r\n```", "  ```json\n{}```  "],
)
def test_accepts_a_response_wrapped_in_one_code_fence(template: str) -> None:
    raw_response = template.replace("{}", generic_output())

    assert parse_generic_response(raw_response).document_type == "invoice"


@pytest.mark.parametrize(
    "raw_response",
    [
        "",
        "not json",
        "{'single': 'quotes'}",
        "Here is the result: {}",
        "```json\n{}\n``` and some commentary",
    ],
)
def test_rejects_output_that_is_not_json(raw_response: str) -> None:
    with pytest.raises(ExtractionResponseError) as exc_info:
        parse_generic_response(raw_response)

    assert exc_info.value.raw_response == raw_response


@pytest.mark.parametrize("raw_response", ["[]", "42", '"text"', "null"])
def test_rejects_json_that_is_not_an_object(raw_response: str) -> None:
    with pytest.raises(ExtractionValidationError, match="must be a JSON object"):
        parse_generic_response(raw_response)


def test_rejects_missing_properties() -> None:
    payload = json.loads(generic_output())
    del payload["summary"]

    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_generic_response(json.dumps(payload))

    assert "summary: missing" in exc_info.value.errors


def test_rejects_unexpected_properties() -> None:
    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_generic_response(generic_output(notes="extra"))

    assert "notes: extra_forbidden" in exc_info.value.errors


def test_rejects_unknown_confidence_values() -> None:
    field = {"name": "total", "value": 1, "data_type": "number", "confidence": "sure"}

    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_generic_response(generic_output(fields=[field]))

    assert "fields.0.confidence: enum" in exc_info.value.errors


def test_error_messages_never_contain_document_values() -> None:
    raw_response = generic_output(document_type="", fields="ACME-SECRET-777")

    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_generic_response(raw_response)

    assert "ACME-SECRET-777" not in str(exc_info.value)
    assert "ACME-SECRET-777" in exc_info.value.raw_response


# --- Structured responses ----------------------------------------------------


def test_parses_structured_data_into_the_model() -> None:
    payload = parse_invoice(
        structured_output({"invoice_number": "INV-1", "total": 63}, CONFIDENCE)
    )

    assert payload.data == Invoice(invoice_number="INV-1", total=63.0)
    assert payload.confidence == {
        "invoice_number": ExtractionConfidence.HIGH,
        "total": ExtractionConfidence.MEDIUM,
    }


def test_parses_structured_data_with_a_json_schema() -> None:
    payload = parse_invoice(
        structured_output({"invoice_number": None, "total": 63.5}, CONFIDENCE),
        output_schema=INVOICE_JSON_SCHEMA,
    )

    assert payload.data == {"invoice_number": None, "total": 63.5}


def test_rejects_data_that_violates_the_model() -> None:
    raw_response = structured_output(
        {"invoice_number": "INV-1", "total": "sixty-three"},
        CONFIDENCE,
    )

    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_invoice(raw_response)

    assert "data.total: float_parsing" in exc_info.value.errors
    assert "sixty-three" not in str(exc_info.value)


def test_rejects_data_that_violates_the_json_schema() -> None:
    raw_response = structured_output(
        {"invoice_number": 12345, "total": -1},
        CONFIDENCE,
    )

    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_invoice(raw_response, output_schema=INVOICE_JSON_SCHEMA)

    assert exc_info.value.errors == (
        "data.invoice_number: type",
        "data.total: minimum",
    )
    assert "12345" not in str(exc_info.value)


def test_rejects_an_invalid_envelope() -> None:
    raw_response = json.dumps({"document_type": "invoice", "summary": "An invoice."})

    with pytest.raises(ExtractionValidationError, match="response envelope") as exc:
        parse_invoice(raw_response)

    assert "data: missing" in exc.value.errors


def test_requires_confidence_for_every_property() -> None:
    raw_response = structured_output(
        {"invoice_number": "INV-1", "total": 63},
        {"invoice_number": "high", "vendor": "low"},
    )

    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_invoice(raw_response)

    assert exc_info.value.errors == (
        "confidence.total: missing",
        "confidence.vendor: unexpected",
    )


def test_long_error_lists_are_shortened_in_the_message() -> None:
    names = [f"field_{index:02}" for index in range(12)]
    schema = {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": names,
    }
    raw_response = structured_output({}, dict.fromkeys(names, "not_found"))

    with pytest.raises(ExtractionValidationError) as exc_info:
        parse_invoice(raw_response, output_schema=schema)

    assert len(exc_info.value.errors) == 12
    assert "and 2 more" in str(exc_info.value)
