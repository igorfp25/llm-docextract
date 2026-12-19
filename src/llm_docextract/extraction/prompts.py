"""Prompt construction for document extraction.

The system prompt in `llm_docextract.guardrails` owns the model's role and the
security rules. The prompts built here carry only the caller's instructions,
the value rules and the required response format. They make no API calls and
do not parse responses.
"""

import json
from typing import Any, Final

_VALUE_RULES: Final = """\
1. Extract information only when it is explicitly present in the document.
   Do not invent values, make unsupported assumptions, or infer missing data.

2. Preserve the meaning of the source information. Normalize values only
   when the conversion is unambiguous.

3. Represent dates using ISO 8601 format (YYYY-MM-DD) when the complete
   date can be determined reliably.

4. Represent numeric values as JSON numbers, not strings.

5. Use null when a value is missing, illegible, or cannot be determined
   reliably. Do not use empty strings or fabricated placeholders.

6. Assign confidence values as follows:
   - high: the value is clearly readable and unambiguous.
   - medium: the value is readable but has some ambiguity.
   - low: the value is uncertain or partially legible.
   - not_found: the value is missing or cannot be determined."""

_GENERIC_RESPONSE_FORMAT: Final = """\
Return exactly one JSON object with this structure:

{
  "document_type": "string",
  "summary": "string",
  "fields": [
    {
      "name": "string",
      "value": "string, number, boolean, object, array, or null",
      "data_type": "string",
      "confidence": "high, medium, low, or not_found"
    }
  ]
}

- Include every relevant piece of information as one entry in fields.
- Use snake_case for field names.
- Preserve the distinction between amounts, percentages, quantities, and
  other values through descriptive field names and data_type values.
- Use an empty fields array if no relevant information can be extracted.
- Do not add top-level properties outside this structure."""

_STRUCTURED_RESPONSE_RULES: Final = """\
- Put the extracted values in "data", following the schema of its property.
- In "confidence", give one confidence value for every top-level property
  of "data".
- When a value is missing and the schema allows null, use null and set its
  confidence to not_found. Never invent a value to satisfy the schema."""

_OUTPUT_DISCIPLINE: Final = """\
Return valid JSON only. Do not include Markdown, code fences, explanations,
or any text outside the JSON object."""


def build_generic_prompt(instructions: str) -> str:
    """Build the prompt for a generic extraction, where the model picks fields."""
    return "\n\n".join(
        (
            _instructions_section(instructions),
            "## Extraction rules\n\n" + _VALUE_RULES,
            "## Required response format\n\n" + _GENERIC_RESPONSE_FORMAT,
            _OUTPUT_DISCIPLINE,
        )
    )


def build_structured_prompt(instructions: str, envelope_schema: dict[str, Any]) -> str:
    """Build the prompt for a schema-guided extraction.

    The envelope schema is included even when the provider enforces it through
    structured outputs, because its descriptions guide the model. It is
    serialized without whitespace: indentation would roughly double its
    length in tokens, and local models often run with small context windows.
    """
    serialized_schema = json.dumps(
        envelope_schema, separators=(",", ":"), ensure_ascii=False
    )

    return "\n\n".join(
        (
            _instructions_section(instructions),
            "## Extraction rules\n\n" + _VALUE_RULES,
            "## Required response format\n\n"
            "Return exactly one JSON object that conforms to this JSON Schema:\n\n"
            f"{serialized_schema}\n\n{_STRUCTURED_RESPONSE_RULES}",
            _OUTPUT_DISCIPLINE,
        )
    )


def _instructions_section(instructions: str) -> str:
    """Render the caller's instructions inside explicit delimiters."""
    return (
        "## Extraction instructions\n\n"
        f"<extraction_instructions>\n{instructions}\n</extraction_instructions>"
    )
