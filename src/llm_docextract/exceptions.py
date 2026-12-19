"""Exception hierarchy for llm-docextract.

Every error this package raises on purpose derives from `DocExtractError`, so a
caller can catch a single base class. The subclasses are grouped by what the
caller, typically an automation workflow, should do next:

- `DocumentError`: the input document cannot be used. Retrying will not help;
  route the document to manual review.
- `LLMError`: the provider could not be reached or returned an unusable
  response. Check `retryable` to decide whether to retry later.
- `ExtractionError`: the model answered, but its output does not satisfy the
  expected structure.
- `ConfigurationError`: settings, arguments or the output schema are invalid.

Error messages never contain document content or extracted values, so they are
safe to log. Model output that failed validation is kept separately in
`ExtractionError.raw_response`.
"""

# HTTP statuses that the Anthropic SDK also treats as transient.
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})


class DocExtractError(Exception):
    """Base class for every error raised by llm-docextract."""

    @property
    def retryable(self) -> bool:
        """Whether sending the same request again later may succeed."""
        return False


class ConfigurationError(DocExtractError, ValueError):
    """Raised when settings, arguments or an output schema are invalid.

    It also derives from `ValueError`, the conventional Python error for
    invalid arguments.
    """


# --- Documents ---------------------------------------------------------------


class DocumentError(DocExtractError):
    """Base class for problems with the input document."""


class DocumentNotFoundError(DocumentError):
    """Raised when a document path does not point to an existing file."""


class UnsupportedDocumentError(DocumentError):
    """Raised when a document type is unsupported or does not match the content."""


class DocumentLimitError(DocumentError):
    """Raised when a document exceeds a configured size or page limit."""


class DocumentProcessingError(DocumentError):
    """Raised when a document is empty, corrupt, encrypted or cannot be rendered."""


# --- LLM provider ------------------------------------------------------------


class LLMError(DocExtractError):
    """Base class for errors raised while communicating with the LLM provider."""


class LLMConnectionError(LLMError):
    """Raised when the LLM provider cannot be reached."""

    @property
    def retryable(self) -> bool:
        """Connection failures are usually transient."""
        return True


class LLMTimeoutError(LLMConnectionError):
    """Raised when the provider does not respond within the configured timeout."""


class LLMRequestError(LLMError):
    """Raised when the provider rejects a request with an HTTP error status.

    Attributes:
        status_code: HTTP status returned by the provider.
    """

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        """Rate limits, overload and server errors are transient; others are not."""
        return self.status_code in _RETRYABLE_STATUS_CODES or self.status_code >= 500


class LLMResponseError(LLMError):
    """Raised when the provider returns a response that cannot be used."""


class LLMResponseTruncatedError(LLMResponseError):
    """Raised when the response was cut off by the output token limit."""


class LLMRefusalError(LLMResponseError):
    """Raised when the model declines to process the request."""


# --- Extraction --------------------------------------------------------------


class ExtractionError(DocExtractError):
    """Base class for model output that does not satisfy the extraction contract.

    Attributes:
        raw_response: The unparsed model output, kept for diagnostics. It can
            contain document data, so it is never part of the error message.
    """

    def __init__(self, message: str, *, raw_response: str) -> None:
        super().__init__(message)
        self.raw_response = raw_response


class ExtractionResponseError(ExtractionError):
    """Raised when the model output is not valid JSON."""


class ExtractionValidationError(ExtractionError):
    """Raised when the model output does not match the expected structure.

    Attributes:
        errors: Where validation failed, for example ``data.total: type``.
            The entries name locations and rules, never extracted values.
    """

    def __init__(
        self,
        message: str,
        *,
        raw_response: str,
        errors: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message, raw_response=raw_response)
        self.errors = errors
