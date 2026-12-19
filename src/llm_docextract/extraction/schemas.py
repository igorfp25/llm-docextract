"""JSON Schema handling for schema-guided extraction.

A caller describes the data it needs with a pydantic model or a JSON Schema
dict. The model is asked to return that data inside an envelope that also
carries the document type, a summary and a confidence per top-level property.
"""

from typing import Any, Final

from jsonschema import Draft202012Validator, SchemaError
from jsonschema.validators import validator_for
from pydantic import BaseModel

from llm_docextract.exceptions import ConfigurationError
from llm_docextract.extraction.models import ExtractionConfidence

type OutputSchema = dict[str, Any] | type[BaseModel]

ENVELOPE_PROPERTIES: Final = ("document_type", "summary", "data", "confidence")

# Keywords meaningful only at the root of the caller's own schema document.
_ROOT_ONLY_KEYWORDS: Final = ("$schema", "$id")


def resolve_output_schema(output_schema: OutputSchema) -> dict[str, Any]:
    """Return the JSON Schema for a pydantic model, or check a JSON Schema dict.

    Args:
        output_schema: A pydantic model class or a JSON Schema dict describing
            a JSON object.

    Returns:
        The JSON Schema describing the requested data.

    Raises:
        ConfigurationError: If the schema is invalid or does not describe a
            JSON object with at least one property.
    """
    if isinstance(output_schema, type) and issubclass(output_schema, BaseModel):
        schema = output_schema.model_json_schema()
    elif isinstance(output_schema, dict):
        check_json_schema(output_schema)
        schema = output_schema
    else:
        raise ConfigurationError(
            "output_schema must be a pydantic model class or a JSON Schema dict."
        )

    properties = schema.get("properties")
    if (
        schema.get("type") != "object"
        or not isinstance(properties, dict)
        or not properties
    ):
        raise ConfigurationError(
            "The output schema must describe a JSON object with at least one property."
        )

    return schema


def check_json_schema(schema: dict[str, Any]) -> None:
    """Check that a dict is a valid JSON Schema.

    The draft is taken from ``$schema`` and defaults to 2020-12.

    Raises:
        ConfigurationError: If the schema is invalid.
    """
    validator_class = validator_for(schema, default=Draft202012Validator)

    try:
        validator_class.check_schema(schema)
    except SchemaError as exc:
        raise ConfigurationError(
            f"The output schema is not a valid JSON Schema: {exc.message}"
        ) from exc


def build_envelope_schema(data_schema: dict[str, Any]) -> dict[str, Any]:
    """Wrap the caller's schema in the response envelope the model must return.

    Definitions (``$defs`` or ``definitions``) are moved to the envelope root,
    so that references inside the caller's schema still resolve.
    """
    data = dict(data_schema)
    for keyword in _ROOT_ONLY_KEYWORDS:
        data.pop(keyword, None)

    definitions: dict[str, Any] = {}
    definitions.update(data.pop("$defs", {}))
    legacy_definitions = data.pop("definitions", None)
    if legacy_definitions:
        # Draft-07 style: rewrite references to the 2020-12 location.
        definitions.update(legacy_definitions)
        data = _rewrite_refs(data)
        definitions = _rewrite_refs(definitions)

    property_names = list(data["properties"])
    confidence_levels = [level.value for level in ExtractionConfidence]

    envelope: dict[str, Any] = {
        "type": "object",
        "properties": {
            "document_type": {
                "type": "string",
                "description": "Type of document, such as invoice or contract.",
            },
            "summary": {
                "type": "string",
                "description": "Brief summary of the document's contents.",
            },
            "data": data,
            "confidence": {
                "type": "object",
                "description": "Confidence for each top-level property of data.",
                "properties": {
                    name: {"type": "string", "enum": confidence_levels}
                    for name in property_names
                },
                "required": property_names,
                "additionalProperties": False,
            },
        },
        "required": list(ENVELOPE_PROPERTIES),
        "additionalProperties": False,
    }

    if definitions:
        envelope["$defs"] = definitions

    return envelope


def _rewrite_refs(value: Any) -> Any:
    """Rewrite ``#/definitions/...`` references to ``#/$defs/...``."""
    if isinstance(value, dict):
        return {
            key: (
                item.replace("#/definitions/", "#/$defs/", 1)
                if key == "$ref" and isinstance(item, str)
                else _rewrite_refs(item)
            )
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [_rewrite_refs(item) for item in value]

    return value
