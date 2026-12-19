"""Adapter for Anthropic and other servers that implement the Messages API.

Provider differences, such as native PDF support or structured outputs, come
from a `ProviderProfile` rather than from branches in this module.
"""

import base64
import logging
from types import TracebackType
from typing import Any, Final, Self

import anthropic

from llm_docextract.config import ENV_PREFIX
from llm_docextract.documents.models import PDF_MIME_TYPE, DocumentInput
from llm_docextract.documents.pdf import render_pdf_pages
from llm_docextract.exceptions import (
    ConfigurationError,
    LLMConnectionError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMResponseTruncatedError,
    LLMTimeoutError,
)
from llm_docextract.llm.client import LLMResponse
from llm_docextract.llm.providers.profiles import ProviderProfile

logger = logging.getLogger(__name__)

_TRUNCATION_STOP_REASONS: Final = frozenset(
    {"max_tokens", "model_context_window_exceeded"}
)

# Provider error messages are included in exceptions to ease troubleshooting,
# but are capped so an unexpectedly large error body cannot flood logs.
_MAX_PROVIDER_MESSAGE_LENGTH: Final = 300


class AnthropicCompatibleClient:
    """LLM client for the Anthropic Messages API and compatible servers.

    Supports Anthropic itself and Ollama's Anthropic-compatible endpoint. The
    client is a context manager; leaving the ``with`` block closes the
    underlying HTTP connection pool.

    Args:
        profile: Capabilities and defaults of the provider.
        model: Model name.
        api_key: API key. When omitted, the profile's placeholder key is used
            if the provider does not require a real one.
        base_url: Endpoint URL. Defaults to the profile's endpoint.
        timeout: Request timeout in seconds.
        max_retries: Retries the SDK performs for transient failures, with
            exponential backoff.
        pdf_render_scale: Zoom factor for rendering PDF pages to images when
            the provider has no native PDF support.

    Raises:
        ConfigurationError: If the model is empty or a required API key is
            missing.
    """

    def __init__(
        self,
        *,
        profile: ProviderProfile,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 300.0,
        max_retries: int = 3,
        pdf_render_scale: float = 2.0,
    ) -> None:
        if not model.strip():
            raise ConfigurationError("A model name is required.")

        if api_key:
            resolved_api_key = api_key
        elif profile.requires_api_key or profile.placeholder_api_key is None:
            raise ConfigurationError(
                f"An API key is required for the {profile.name!r} provider. "
                f"Set {ENV_PREFIX}API_KEY."
            )
        else:
            resolved_api_key = profile.placeholder_api_key

        self._profile = profile
        self._model = model
        self._pdf_render_scale = pdf_render_scale

        # Passing the key and the endpoint explicitly stops the SDK from reading
        # ANTHROPIC_* variables, so only this package's settings apply.
        self._client = anthropic.Anthropic(
            api_key=resolved_api_key,
            base_url=base_url or profile.default_base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    @property
    def provider(self) -> str:
        """Return the provider name."""
        return self._profile.name

    @property
    def model(self) -> str:
        """Return the configured model name."""
        return self._model

    def analyze_document(
        self,
        document: DocumentInput,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int,
        output_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a document and a prompt to the model and return its response.

        Raises:
            ConfigurationError: If the prompt is empty, ``max_tokens`` is not
                positive, or the output schema cannot be used.
            DocumentProcessingError: If PDF pages cannot be rendered.
            LLMError: If the provider fails or returns an unusable response.
        """
        if not prompt.strip():
            raise ConfigurationError("Prompt cannot be empty.")

        if max_tokens <= 0:
            raise ConfigurationError("max_tokens must be greater than zero.")

        # Documents come before the instructions, as Anthropic recommends.
        content = [*self._build_document_blocks(document), _text_block(prompt)]

        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
            **self._profile.extra_request_params,
        }

        if system_prompt:
            request["system"] = system_prompt

        if output_schema is not None and self._profile.supports_structured_outputs:
            request["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": _to_structured_output_schema(output_schema),
                }
            }

        logger.debug(
            "Sending request: provider=%s model=%s content_blocks=%d "
            "structured_output=%s",
            self.provider,
            self._model,
            len(content),
            "output_config" in request,
        )

        return self._to_llm_response(self._create_message(request))

    def close(self) -> None:
        """Close the underlying HTTP client and release its connections."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # --- Request construction ------------------------------------------------

    def _build_document_blocks(self, document: DocumentInput) -> list[dict[str, Any]]:
        """Translate a document into content blocks the provider accepts."""
        if document.mime_type != PDF_MIME_TYPE:
            return [_image_block(document.content, document.mime_type)]

        if self._profile.supports_native_pdf:
            # The provider reads the original PDF, including its text layer.
            return [_pdf_block(document.content)]

        # Otherwise send one labelled image per page, preserving page order.
        blocks: list[dict[str, Any]] = []
        pages = render_pdf_pages(document.content, scale=self._pdf_render_scale)
        for page_number, png in enumerate(pages, start=1):
            blocks.append(_text_block(f"Page {page_number}:"))
            blocks.append(_image_block(png, "image/png"))
        return blocks

    # --- Response handling ---------------------------------------------------

    def _create_message(self, request: dict[str, Any]) -> anthropic.types.Message:
        """Call the Messages API and translate SDK errors into package errors."""
        provider = self.provider

        try:
            # Unpacking a dict hides which overload applies, so annotate it.
            message: anthropic.types.Message = self._client.messages.create(**request)
            return message

        except anthropic.APITimeoutError as exc:
            raise LLMTimeoutError(
                f"The {provider!r} provider did not respond within the timeout."
            ) from exc

        except anthropic.APIConnectionError as exc:
            raise LLMConnectionError(
                f"Could not connect to the {provider!r} provider."
            ) from exc

        except anthropic.APIStatusError as exc:
            raise LLMRequestError(
                f"The {provider!r} provider rejected the request with status "
                f"{exc.status_code}: {_provider_message(exc)}",
                status_code=exc.status_code,
            ) from exc

        except anthropic.APIError as exc:
            raise LLMResponseError(
                f"The {provider!r} provider returned an unexpected response."
            ) from exc

    def _to_llm_response(self, message: anthropic.types.Message) -> LLMResponse:
        """Check why the model stopped and normalize the response."""
        stop_reason = message.stop_reason

        if stop_reason in _TRUNCATION_STOP_REASONS:
            raise LLMResponseTruncatedError(
                f"The model response was cut off before it was complete "
                f"(stop reason: {stop_reason}). Increase "
                f"{ENV_PREFIX}MAX_OUTPUT_TOKENS or send a smaller document."
            )

        if stop_reason == "refusal":
            raise LLMRefusalError("The model declined to process this request.")

        # The Messages API can return several block types; only text is used.
        text = "".join(block.text for block in message.content if block.type == "text")

        if not text:
            raise LLMResponseError("The model returned no text content.")

        usage = message.usage
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=message.model or self._model,
            stop_reason=stop_reason,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            request_id=getattr(message, "_request_id", None),
        )


def _to_structured_output_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapt a JSON Schema to the subset that structured outputs accept.

    The SDK helper drops unsupported constraints (for example ``minimum``) into
    descriptions and closes every object with ``additionalProperties: false``.
    The extraction service still validates the output against the original
    schema, so dropped constraints are enforced locally.
    """
    try:
        return anthropic.transform_schema(schema)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"The output schema cannot be used with structured outputs: {exc}"
        ) from exc


def _provider_message(exc: anthropic.APIStatusError) -> str:
    """Extract the human-readable message from a provider error response."""
    message = exc.message
    body = exc.body

    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            message = error["message"]

    if len(message) > _MAX_PROVIDER_MESSAGE_LENGTH:
        return message[: _MAX_PROVIDER_MESSAGE_LENGTH - 3] + "..."
    return message


def _text_block(text: str) -> dict[str, Any]:
    """Build a text content block."""
    return {"type": "text", "text": text}


def _image_block(content: bytes, mime_type: str) -> dict[str, Any]:
    """Build a base64 image content block."""
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": mime_type, "data": _b64(content)},
    }


def _pdf_block(content: bytes) -> dict[str, Any]:
    """Build a native PDF document content block."""
    return {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": PDF_MIME_TYPE,
            "data": _b64(content),
        },
    }


def _b64(content: bytes) -> str:
    """Encode bytes as standard base64 text."""
    return base64.standard_b64encode(content).decode("ascii")
