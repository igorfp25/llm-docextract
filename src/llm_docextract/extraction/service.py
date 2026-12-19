"""Orchestration of document extraction.

The service validates the document, builds the prompt, calls the injected LLM
client and validates the response. Provider-specific communication stays in the
client, so the service works unchanged with any provider.
"""

import logging
import time
from typing import Any, overload

from pydantic import BaseModel

from llm_docextract.config import Settings, get_settings
from llm_docextract.documents.validation import validate_document
from llm_docextract.extraction.models import (
    ExtractionMetadata,
    ExtractionRequest,
    ExtractionResult,
    StructuredExtractionResult,
)
from llm_docextract.extraction.parser import (
    parse_generic_response,
    parse_structured_response,
)
from llm_docextract.extraction.prompts import (
    build_generic_prompt,
    build_structured_prompt,
)
from llm_docextract.extraction.schemas import (
    OutputSchema,
    build_envelope_schema,
    resolve_output_schema,
)
from llm_docextract.guardrails.prompt_injection import (
    DOCUMENT_EXTRACTION_SYSTEM_PROMPT,
)
from llm_docextract.llm.client import LLMClient, LLMResponse

logger = logging.getLogger(__name__)


class ExtractionService:
    """Extract information from documents with an injected LLM client.

    Injecting the client keeps the service independent of any provider and
    lets tests replace the provider with a stub.

    Args:
        llm_client: Client for the LLM provider. The service does not close
            it; the caller owns its lifecycle.
        settings: Settings that provide the document limits and the output
            token limit. When omitted, they are loaded from the environment.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        settings: Settings | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._settings = settings or get_settings()

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        """Extract information in the generic format, where the model picks fields.

        Use this when the fields are not known in advance. When they are, prefer
        `extract_structured`, which returns data in the shape you define.

        Raises:
            DocumentError: If the document exceeds a limit or cannot be read.
            LLMError: If the provider fails or returns an unusable response.
            ExtractionError: If the model output is not valid JSON or does not
                match the generic structure.
        """
        prompt = build_generic_prompt(request.instructions)
        response, metadata = self._analyze(request, prompt, output_schema=None)
        payload = parse_generic_response(response.text)

        return ExtractionResult(
            document_type=payload.document_type,
            summary=payload.summary,
            fields=payload.fields,
            metadata=metadata,
        )

    @overload
    def extract_structured[ModelT: BaseModel](
        self,
        request: ExtractionRequest,
        output_schema: type[ModelT],
    ) -> StructuredExtractionResult[ModelT]: ...

    @overload
    def extract_structured(
        self,
        request: ExtractionRequest,
        output_schema: dict[str, Any],
    ) -> StructuredExtractionResult[dict[str, Any]]: ...

    def extract_structured(
        self,
        request: ExtractionRequest,
        output_schema: OutputSchema,
    ) -> StructuredExtractionResult[Any]:
        """Extract data in the shape of a caller-defined schema.

        Args:
            request: Document and extraction instructions.
            output_schema: A pydantic model class, or a JSON Schema dict that
                describes a JSON object.

        Returns:
            The validated result. Its ``data`` is an instance of the model
            class, or a dict that satisfies the JSON Schema.

        Raises:
            ConfigurationError: If the output schema is invalid.
            DocumentError: If the document exceeds a limit or cannot be read.
            LLMError: If the provider fails or returns an unusable response.
            ExtractionError: If the model output is not valid JSON or does not
                match the schema.
        """
        data_schema = resolve_output_schema(output_schema)
        envelope_schema = build_envelope_schema(data_schema)
        prompt = build_structured_prompt(request.instructions, envelope_schema)

        response, metadata = self._analyze(
            request, prompt, output_schema=envelope_schema
        )
        payload = parse_structured_response(
            response.text,
            output_schema=output_schema,
            data_schema=data_schema,
        )

        return StructuredExtractionResult(
            document_type=payload.document_type,
            summary=payload.summary,
            data=payload.data,
            confidence=payload.confidence,
            metadata=metadata,
        )

    def _analyze(
        self,
        request: ExtractionRequest,
        prompt: str,
        *,
        output_schema: dict[str, Any] | None,
    ) -> tuple[LLMResponse, ExtractionMetadata]:
        """Validate the document, call the LLM and describe the call."""
        # Enforce resource limits before anything is sent to the provider.
        validate_document(
            request.document,
            max_size_bytes=self._settings.max_document_size_bytes,
            max_pdf_pages=self._settings.max_pdf_pages,
        )

        started = time.perf_counter()
        response = self._llm_client.analyze_document(
            request.document,
            prompt,
            system_prompt=DOCUMENT_EXTRACTION_SYSTEM_PROMPT,
            max_tokens=self._settings.max_output_tokens,
            output_schema=output_schema,
        )
        duration_ms = round((time.perf_counter() - started) * 1000)

        logger.info(
            "LLM request completed: provider=%s model=%s duration_ms=%d "
            "input_tokens=%s output_tokens=%s request_id=%s",
            response.provider,
            response.model,
            duration_ms,
            response.input_tokens,
            response.output_tokens,
            response.request_id,
        )

        metadata = ExtractionMetadata(
            provider=response.provider,
            model=response.model,
            stop_reason=response.stop_reason,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            request_id=response.request_id,
            duration_ms=duration_ms,
        )
        return response, metadata
