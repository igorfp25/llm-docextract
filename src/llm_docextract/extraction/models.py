"""Data contracts for extraction requests and results.

The models contain no domain-specific fields, such as invoice numbers: the
consuming application describes what it needs through instructions and,
optionally, an output schema.
"""

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from llm_docextract.documents.models import DocumentInput


class ExtractionConfidence(StrEnum):
    """Qualitative confidence assigned to an extracted value."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NOT_FOUND = "not_found"

    @classmethod
    def _missing_(cls, value: object) -> ExtractionConfidence | None:
        """Accept any letter case, since models sometimes capitalize values."""
        if isinstance(value, str):
            normalized = value.strip().lower()
            for member in cls:
                if member.value == normalized:
                    return member
        return None


class ExtractionRequest(BaseModel):
    """A document and the instructions describing what to extract from it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document: DocumentInput = Field(
        description="Document to be analyzed by the language model."
    )
    instructions: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ] = Field(description="Instructions describing what information to extract.")


class ExtractedField(BaseModel):
    """One value extracted by a generic extraction."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Field name in snake_case.")
    value: Any = Field(
        description="Extracted value, or None when the value was not found."
    )
    data_type: str = Field(
        min_length=1,
        description="Data type of the extracted value, such as string or number.",
    )
    confidence: ExtractionConfidence = Field(
        description="Qualitative confidence assigned to the extracted value."
    )


class ExtractionMetadata(BaseModel):
    """How a result was produced, for cost tracking, auditing and support."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    request_id: str | None = None
    duration_ms: int = Field(ge=0, description="Duration of the LLM request.")


class ExtractionResult(BaseModel):
    """Result of a generic extraction, in which the model chooses the fields."""

    model_config = ConfigDict(extra="forbid")

    document_type: str = Field(
        min_length=1,
        description="Identified type of document, such as invoice or contract.",
    )
    summary: str = Field(description="Brief summary of the document's contents.")
    fields: list[ExtractedField] = Field(
        description="Fields extracted from the document."
    )
    metadata: ExtractionMetadata


class StructuredExtractionResult[DataT](BaseModel):
    """Result of a schema-guided extraction.

    ``data`` has the shape of the caller's output schema: an instance of the
    pydantic model that was passed, or a ``dict`` validated against the JSON
    Schema that was passed.
    """

    model_config = ConfigDict(extra="forbid")

    document_type: str = Field(
        min_length=1,
        description="Identified type of document, such as invoice or contract.",
    )
    summary: str = Field(description="Brief summary of the document's contents.")
    data: DataT = Field(description="Extracted data matching the output schema.")
    confidence: dict[str, ExtractionConfidence] = Field(
        description="Confidence for each top-level property of the output schema."
    )
    metadata: ExtractionMetadata
