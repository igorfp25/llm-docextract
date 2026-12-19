"""Tests for the extraction request and result models."""

import pytest
from pydantic import BaseModel, ValidationError

from llm_docextract.extraction.models import (
    ExtractedField,
    ExtractionConfidence,
    ExtractionMetadata,
    ExtractionRequest,
    StructuredExtractionResult,
)
from tests.helpers import pdf_document

METADATA = ExtractionMetadata(provider="fake", model="fake-model", duration_ms=5)


class Totals(BaseModel):
    total: float | None


def test_request_strips_the_instructions() -> None:
    request = ExtractionRequest(
        document=pdf_document(),
        instructions="  Extract the totals.  ",
    )

    assert request.instructions == "Extract the totals."


@pytest.mark.parametrize("instructions", ["", "   "])
def test_request_rejects_blank_instructions(instructions: str) -> None:
    with pytest.raises(ValidationError):
        ExtractionRequest(document=pdf_document(), instructions=instructions)


def test_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="output_schema"):
        ExtractionRequest.model_validate(
            {
                "document": pdf_document(),
                "instructions": "Extract.",
                "output_schema": {},
            }
        )


@pytest.mark.parametrize("value", ["high", "HIGH", " Medium ", "Not_Found"])
def test_confidence_accepts_any_letter_case(value: str) -> None:
    assert ExtractionConfidence(value).value == value.strip().lower()


def test_confidence_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="certain"):
        ExtractionConfidence("certain")

    with pytest.raises(ValueError, match="1 is not a valid"):
        ExtractionConfidence(1)  # type: ignore[arg-type]


def test_extracted_field_accepts_a_missing_value() -> None:
    field = ExtractedField(
        name="due_date",
        value=None,
        data_type="date",
        confidence=ExtractionConfidence.NOT_FOUND,
    )

    assert field.value is None


def test_extracted_field_rejects_unknown_confidence() -> None:
    with pytest.raises(ValidationError, match="confidence"):
        ExtractedField.model_validate(
            {"name": "total", "value": 1, "data_type": "number", "confidence": "sure"}
        )


def test_structured_result_keeps_model_instances_and_serializes_them() -> None:
    result = StructuredExtractionResult(
        document_type="invoice",
        summary="An invoice.",
        data=Totals(total=63.0),
        confidence={"total": ExtractionConfidence.HIGH},
        metadata=METADATA,
    )

    assert isinstance(result.data, Totals)
    assert result.model_dump(mode="json")["data"] == {"total": 63.0}
    assert result.model_dump(mode="json")["confidence"] == {"total": "high"}
