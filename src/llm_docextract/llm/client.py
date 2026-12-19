"""Provider-neutral contract between the extraction service and LLM adapters."""

from dataclasses import dataclass
from types import TracebackType
from typing import Any, Protocol, Self

from llm_docextract.documents.models import DocumentInput


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned by every provider adapter.

    Attributes:
        text: Text content of the response.
        provider: Name of the provider that produced the response.
        model: Model that produced the response.
        stop_reason: Why the model stopped generating, if reported.
        input_tokens: Input tokens billed for the request, if reported.
        output_tokens: Output tokens billed for the response, if reported.
        request_id: Provider request identifier for support cases, if reported.
    """

    text: str
    provider: str
    model: str
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    request_id: str | None = None


class LLMClient(Protocol):
    """Contract implemented by every LLM provider adapter.

    Services depend on this protocol rather than on a concrete provider, so a
    provider can be replaced without changing the code that uses it. Clients
    are context managers that release their connection pool on exit.
    """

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

        The adapter translates the document into the input format its provider
        requires, such as a native PDF block or one image per page.

        Args:
            document: Document to analyze.
            prompt: Instructions for the model.
            system_prompt: Optional trusted system instructions.
            max_tokens: Maximum number of tokens the model may generate.
            output_schema: JSON Schema the response must follow. Providers that
                support structured outputs enforce it; the others rely on the
                prompt, and the caller validates the response.

        Raises:
            LLMError: If the provider fails or returns an unusable response.
        """
        ...

    def close(self) -> None:
        """Release resources held by the client."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
