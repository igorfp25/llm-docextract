"""Parsing and validation of model output.

The parser converts raw model output into validated data. It makes no LLM
calls and does not repair malformed output. The only normalization it applies
is removing a Markdown code fence that wraps the whole response, which small
local models often add despite instructions.
"""

import json
import re
from typing import Any, Final

from jsonschema import Draft202012Validator
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_docextract.exceptions import (
    ExtractionResponseError,
    ExtractionValidationError,
)
from llm_docextract.extraction.models import ExtractedField, ExtractionConfidence
from llm_docextract.extraction.schemas import OutputSchema

_FENCED_JSON: Final = re.compile(
    r"\A```[a-zA-Z]*[ \t]*\r?\n(?P<body>.*?)\r?\n?```\Z",
    re.DOTALL,
)

# Long lists of problems are cut short; the first ones identify the cause.
_MAX_REPORTED_ERRORS: Final = 10


class GenericPayload(BaseModel):
    """The JSON object a model must return for a generic extraction."""

    model_config = ConfigDict(extra="forbid")

    document_type: str = Field(min_length=1)
    summary: str
    fields: list[ExtractedField]


class StructuredPayload(BaseModel):
    """The JSON envelope a model must return for a schema-guided extraction."""

    model_config = ConfigDict(extra="forbid")

    document_type: str = Field(min_length=1)
    summary: str
    data: Any
    confidence: dict[str, ExtractionConfidence]


def parse_generic_response(raw_response: str) -> GenericPayload:
    """Parse and validate the output of a generic extraction.

    Raises:
        ExtractionResponseError: If the output is not valid JSON.
        ExtractionValidationError: If the JSON does not match the structure.
    """
    payload = _load_json_object(raw_response)

    try:
        return GenericPayload.model_validate(payload)
    except ValidationError as exc:
        raise _validation_error(
            "The model output does not match the expected extraction structure.",
            raw_response,
            _pydantic_error_locations(exc),
        ) from exc


def parse_structured_response(
    raw_response: str,
    *,
    output_schema: OutputSchema,
    data_schema: dict[str, Any],
) -> StructuredPayload:
    """Parse the output of a schema-guided extraction and validate its data.

    Args:
        raw_response: Raw model output.
        output_schema: The caller's pydantic model class or JSON Schema dict.
        data_schema: JSON Schema of the data, as resolved from
            ``output_schema``.

    Returns:
        The envelope, whose ``data`` is a model instance when ``output_schema``
        is a pydantic model, or the validated dict otherwise.

    Raises:
        ExtractionResponseError: If the output is not valid JSON.
        ExtractionValidationError: If the envelope, the data or the confidence
            values do not match the expected structure.
    """
    try:
        payload = StructuredPayload.model_validate(_load_json_object(raw_response))
    except ValidationError as exc:
        raise _validation_error(
            "The model output does not match the expected response envelope.",
            raw_response,
            _pydantic_error_locations(exc),
        ) from exc

    expected = set(data_schema["properties"])
    actual = set(payload.confidence)
    if actual != expected:
        problems = [f"confidence.{name}: missing" for name in sorted(expected - actual)]
        problems += [
            f"confidence.{name}: unexpected" for name in sorted(actual - expected)
        ]
        raise _validation_error(
            "The model output has no confidence value for some properties.",
            raw_response,
            problems,
        )

    if isinstance(output_schema, type):
        try:
            data: Any = output_schema.model_validate(payload.data)
        except ValidationError as exc:
            raise _validation_error(
                "The extracted data does not match the output schema.",
                raw_response,
                _pydantic_error_locations(exc, prefix="data"),
            ) from exc
    else:
        _validate_with_json_schema(payload.data, output_schema, raw_response)
        data = payload.data

    return payload.model_copy(update={"data": data})


def _load_json_object(raw_response: str) -> dict[str, Any]:
    """Decode model output that must contain exactly one JSON object."""
    text = raw_response.strip()
    fenced = _FENCED_JSON.match(text)
    if fenced:
        text = fenced.group("body")

    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExtractionResponseError(
            "The model output is not valid JSON.",
            raw_response=raw_response,
        ) from exc

    if not isinstance(decoded, dict):
        raise _validation_error(
            "The model output must be a JSON object.",
            raw_response,
            [f"(root): expected an object, got {type(decoded).__name__}"],
        )

    return decoded


def _validate_with_json_schema(
    data: Any,
    schema: dict[str, Any],
    raw_response: str,
) -> None:
    """Validate extracted data against the caller's JSON Schema."""
    validator_class = validator_for(schema, default=Draft202012Validator)
    validator = validator_class(schema)
    errors = sorted(validator.iter_errors(data), key=lambda error: list(error.path))

    if errors:
        # Report where and which rule failed, never the offending value.
        locations = [
            ".".join(["data", *(str(part) for part in error.path)])
            + f": {error.validator}"
            for error in errors
        ]
        raise _validation_error(
            "The extracted data does not match the output schema.",
            raw_response,
            locations,
        )


def _pydantic_error_locations(
    exc: ValidationError,
    *,
    prefix: str | None = None,
) -> list[str]:
    """Describe pydantic validation errors by location and type only."""
    locations = []
    for error in exc.errors():
        parts = [prefix] if prefix else []
        parts += [str(part) for part in error["loc"]]
        locations.append(f"{'.'.join(parts) or '(root)'}: {error['type']}")
    return locations


def _validation_error(
    message: str,
    raw_response: str,
    locations: list[str],
) -> ExtractionValidationError:
    """Build a validation error whose message lists the first problems."""
    reported = locations[:_MAX_REPORTED_ERRORS]
    details = "; ".join(reported)
    if len(locations) > len(reported):
        details += f"; and {len(locations) - len(reported)} more"

    return ExtractionValidationError(
        f"{message} Problems: {details}." if details else message,
        raw_response=raw_response,
        errors=tuple(locations),
    )
