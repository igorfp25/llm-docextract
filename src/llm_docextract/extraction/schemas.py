"""JSON Schema handling for schema-guided extraction.

A caller describes the data it needs with a pydantic model or a JSON Schema
dict. The model is asked to return that data inside an envelope that also
carries the document type, a summary and a confidence per top-level property.

References (``$ref``) may only point to definitions inside the schema. They are
checked before any provider call, so nothing is fetched from the network and a
broken reference cannot fail after the model has answered.
"""

from collections.abc import Iterator
from typing import Any, Final
from urllib.parse import unquote

from jsonschema import Draft202012Validator, SchemaError
from jsonschema.validators import validator_for
from pydantic import BaseModel

from llm_docextract.exceptions import ConfigurationError
from llm_docextract.extraction.models import ExtractionConfidence

type OutputSchema = dict[str, Any] | type[BaseModel]

ENVELOPE_PROPERTIES: Final = ("document_type", "summary", "data", "confidence")

# Keywords meaningful only at the root of the caller's own schema document.
_ROOT_ONLY_KEYWORDS: Final = ("$schema", "$id")

# The envelope keeps the caller's definitions at its root, so only references
# to them still resolve once the schema is wrapped.
_DEFINITION_REFERENCE_PREFIXES: Final = ("#/$defs/", "#/definitions/")

# Keywords that change how references resolve, which the envelope cannot keep.
_UNSUPPORTED_REFERENCE_KEYWORDS: Final = ("$dynamicRef", "$recursiveRef")


def resolve_output_schema(output_schema: OutputSchema) -> dict[str, Any]:
    """Return the JSON Schema for a pydantic model, or check a JSON Schema dict.

    Args:
        output_schema: A pydantic model class or a JSON Schema dict describing
            a JSON object.

    Returns:
        The JSON Schema describing the requested data.

    Raises:
        ConfigurationError: If the schema is invalid, does not describe a JSON
            object with at least one property, or has a reference that does not
            point to one of its own definitions.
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

    _check_references(schema)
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


def _check_references(schema: dict[str, Any]) -> None:
    """Check that every reference points to a definition the schema contains.

    Every string-valued ``$ref`` is checked, wherever it appears, so a reference
    can never reach the validator unchecked. The validator would otherwise
    download references to URLs, and report a missing definition only after the
    model has answered.

    Raises:
        ConfigurationError: If a reference points anywhere else, such as to a
            URL or into the schema's properties, or to a missing definition. Also
            if the schema uses dynamic references or an ``$id`` below its root,
            which change how references resolve.
    """
    for keyword, value, at_root in _string_keywords(schema):
        if keyword == "$ref":
            _check_definition_reference(schema, value)
        elif keyword in _UNSUPPORTED_REFERENCE_KEYWORDS:
            raise ConfigurationError(
                f"The output schema uses {keyword}, which is not supported."
            )
        elif keyword == "$id" and not at_root:
            raise ConfigurationError(
                "The output schema has an $id below its root, which is not "
                "supported: references must resolve against the root."
            )


def _check_definition_reference(schema: dict[str, Any], reference: str) -> None:
    """Check that a reference points to a definition the schema contains.

    Raises:
        ConfigurationError: If the reference is unsupported or points nowhere.
    """
    if not reference.startswith(_DEFINITION_REFERENCE_PREFIXES):
        raise ConfigurationError(
            f"The output schema has an unsupported reference {reference!r}. "
            "References must point to definitions in the same schema, such as "
            "'#/$defs/Address'."
        )

    # The fragment is a JSON Pointer: percent-decoded first, then split into
    # names in which "~1" stands for "/" and "~0" for "~".
    target: Any = schema
    for token in unquote(reference[2:]).split("/"):
        name = token.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict) and name in target:
            target = target[name]
        elif isinstance(target, list) and name.isdigit() and int(name) < len(target):
            target = target[int(name)]
        else:
            raise ConfigurationError(
                f"The output schema references {reference!r}, which it does not define."
            )


def _string_keywords(
    node: Any, *, at_root: bool = True
) -> Iterator[tuple[str, str, bool]]:
    """Yield ``(key, value, at_root)`` for every string value in a JSON document."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str):
                yield key, value, at_root
            else:
                yield from _string_keywords(value, at_root=False)
    elif isinstance(node, list):
        for item in node:
            yield from _string_keywords(item, at_root=False)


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
