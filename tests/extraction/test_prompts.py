"""Tests for prompt construction."""

import json

from llm_docextract.extraction.prompts import (
    build_generic_prompt,
    build_structured_prompt,
)
from llm_docextract.extraction.schemas import build_envelope_schema

ENVELOPE = build_envelope_schema(
    {
        "type": "object",
        "properties": {"supplier": {"type": "string", "description": "Société"}},
        "required": ["supplier"],
    }
)


def test_generic_prompt_delimits_the_instructions() -> None:
    prompt = build_generic_prompt("Extract the totals.")

    assert (
        "<extraction_instructions>\nExtract the totals.\n</extraction_instructions>"
        in prompt
    )


def test_generic_prompt_describes_the_rules_and_the_format() -> None:
    prompt = build_generic_prompt("Extract the totals.")

    assert "ISO 8601" in prompt
    assert "not_found" in prompt
    assert '"fields": [' in prompt
    assert "Return valid JSON only" in prompt


def test_structured_prompt_embeds_the_envelope_schema() -> None:
    prompt = build_structured_prompt("Extract the supplier.", ENVELOPE)

    assert json.dumps(ENVELOPE, separators=(",", ":"), ensure_ascii=False) in prompt
    assert "Société" in prompt
    assert "Extract the supplier." in prompt
    assert '"fields": [' not in prompt


def test_prompts_leave_role_and_security_to_the_system_prompt() -> None:
    for prompt in (
        build_generic_prompt("Extract."),
        build_structured_prompt("Extract.", ENVELOPE),
    ):
        assert "You are" not in prompt
        assert "SECURITY RULES" not in prompt
