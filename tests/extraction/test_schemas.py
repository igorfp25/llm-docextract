"""Tests for output schema resolution and the response envelope."""

import copy
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel

from llm_docextract.exceptions import ConfigurationError
from llm_docextract.extraction.schemas import (
    build_envelope_schema,
    resolve_output_schema,
)

INVOICE_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://example.test/invoice.json",
    "type": "object",
    "properties": {
        "invoice_number": {"type": ["string", "null"]},
        "total": {"type": ["number", "null"], "minimum": 0},
    },
    "required": ["invoice_number", "total"],
}


class LineItem(BaseModel):
    description: str
    amount: float | None


class Invoice(BaseModel):
    invoice_number: str | None
    lines: list[LineItem]


def envelope_instance(data: Any, confidence: dict[str, str]) -> dict[str, Any]:
    return {
        "document_type": "invoice",
        "summary": "An invoice.",
        "data": data,
        "confidence": confidence,
    }


def test_resolves_a_pydantic_model() -> None:
    schema = resolve_output_schema(Invoice)

    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"invoice_number", "lines"}


def test_accepts_a_valid_json_schema() -> None:
    assert resolve_output_schema(INVOICE_SCHEMA) is INVOICE_SCHEMA


def test_rejects_an_invalid_json_schema() -> None:
    schema = {"type": "object", "properties": {"total": {"type": "money"}}}

    with pytest.raises(ConfigurationError, match="not a valid JSON Schema"):
        resolve_output_schema(schema)


def test_validates_the_schema_against_its_declared_draft() -> None:
    # In draft-04, exclusiveMinimum is a boolean; in 2020-12 it must be a number.
    draft_04_schema = {
        "$schema": "http://json-schema.org/draft-04/schema#",
        "type": "object",
        "properties": {
            "total": {"type": "number", "minimum": 0, "exclusiveMinimum": True}
        },
    }

    resolve_output_schema(draft_04_schema)

    undeclared = {
        key: value for key, value in draft_04_schema.items() if key != "$schema"
    }
    with pytest.raises(ConfigurationError):
        resolve_output_schema(undeclared)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array", "items": {"type": "string"}},
        {"type": "object"},
        {"type": "object", "properties": {}},
        {"properties": {"total": {"type": "number"}}},
    ],
)
def test_requires_an_object_with_properties(schema: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError, match="at least one property"):
        resolve_output_schema(schema)


@pytest.mark.parametrize("value", ["invoice", ["total"], int])
def test_rejects_values_that_are_not_schemas(value: object) -> None:
    with pytest.raises(ConfigurationError, match="pydantic model class or a JSON"):
        resolve_output_schema(cast(Any, value))


def test_envelope_wraps_the_data_schema() -> None:
    envelope = build_envelope_schema(INVOICE_SCHEMA)

    assert envelope["required"] == ["document_type", "summary", "data", "confidence"]
    assert envelope["additionalProperties"] is False
    assert envelope["properties"]["data"]["properties"] == INVOICE_SCHEMA["properties"]

    confidence = envelope["properties"]["confidence"]
    assert list(confidence["properties"]) == ["invoice_number", "total"]
    assert confidence["required"] == ["invoice_number", "total"]
    assert confidence["additionalProperties"] is False
    assert confidence["properties"]["total"]["enum"] == [
        "high",
        "medium",
        "low",
        "not_found",
    ]

    Draft202012Validator.check_schema(envelope)


def test_envelope_drops_keywords_that_belong_to_the_root() -> None:
    data = build_envelope_schema(INVOICE_SCHEMA)["properties"]["data"]

    assert "$schema" not in data
    assert "$id" not in data


def test_envelope_does_not_modify_the_input() -> None:
    original = copy.deepcopy(INVOICE_SCHEMA)

    build_envelope_schema(INVOICE_SCHEMA)

    assert original == INVOICE_SCHEMA


def test_envelope_moves_definitions_to_the_root() -> None:
    envelope = build_envelope_schema(resolve_output_schema(Invoice))

    assert "LineItem" in envelope["$defs"]
    assert "$defs" not in envelope["properties"]["data"]

    valid = envelope_instance(
        {"invoice_number": "INV-1", "lines": [{"description": "Water", "amount": 2.5}]},
        {"invoice_number": "high", "lines": "medium"},
    )
    invalid = envelope_instance(
        {"invoice_number": "INV-1", "lines": [{"amount": 2.5}]},
        {"invoice_number": "high", "lines": "medium"},
    )
    validator = Draft202012Validator(envelope)
    assert validator.is_valid(valid)
    assert not validator.is_valid(invalid)


def test_envelope_rewrites_draft_07_definitions() -> None:
    legacy = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "definitions": {"Money": {"type": "number", "minimum": 0}},
        "properties": {"total": {"$ref": "#/definitions/Money"}},
        "required": ["total"],
    }

    envelope = build_envelope_schema(legacy)

    assert envelope["$defs"] == {"Money": {"type": "number", "minimum": 0}}
    assert envelope["properties"]["data"]["properties"]["total"] == {
        "$ref": "#/$defs/Money"
    }
    validator = Draft202012Validator(envelope)
    assert validator.is_valid(envelope_instance({"total": 5}, {"total": "high"}))
    assert not validator.is_valid(envelope_instance({"total": -5}, {"total": "high"}))
