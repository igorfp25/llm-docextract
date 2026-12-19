"""Resource-limit and structure checks applied before a document reaches an LLM."""

from typing import Final

from llm_docextract.documents.models import PDF_MIME_TYPE, DocumentInput
from llm_docextract.documents.pdf import count_pdf_pages
from llm_docextract.exceptions import ConfigurationError, DocumentLimitError

_BYTES_PER_MB: Final = 1024 * 1024


def ensure_within_size_limit(size_bytes: int, max_size_bytes: int) -> None:
    """Reject a document whose size exceeds the limit.

    Raises:
        ConfigurationError: If ``max_size_bytes`` is not positive.
        DocumentLimitError: If ``size_bytes`` exceeds ``max_size_bytes``.
    """
    if max_size_bytes <= 0:
        raise ConfigurationError("max_size_bytes must be greater than zero.")

    if size_bytes > max_size_bytes:
        raise DocumentLimitError(
            f"Document size {_format_megabytes(size_bytes)} exceeds the "
            f"maximum permitted size of {_format_megabytes(max_size_bytes)}."
        )


def validate_document(
    document: DocumentInput,
    *,
    max_size_bytes: int,
    max_pdf_pages: int,
) -> None:
    """Check a document against resource limits before LLM processing.

    Every document is checked against the size limit. PDFs must also open
    without a password and stay within the page limit.

    Args:
        document: Document to validate.
        max_size_bytes: Maximum permitted document size in bytes.
        max_pdf_pages: Maximum permitted number of PDF pages.

    Raises:
        ConfigurationError: If a limit is not positive.
        DocumentLimitError: If the document exceeds a limit.
        DocumentProcessingError: If a PDF cannot be opened or has no pages.
    """
    if max_pdf_pages <= 0:
        raise ConfigurationError("max_pdf_pages must be greater than zero.")

    # Check the size first: it is free, while opening a PDF is not.
    ensure_within_size_limit(document.size_bytes, max_size_bytes)

    if document.mime_type != PDF_MIME_TYPE:
        return

    page_count = count_pdf_pages(document.content)

    if page_count > max_pdf_pages:
        raise DocumentLimitError(
            f"PDF has {page_count} pages, which exceeds the maximum permitted "
            f"page count of {max_pdf_pages}."
        )


def _format_megabytes(size_bytes: int) -> str:
    """Format a byte count as megabytes for error messages."""
    return f"{size_bytes / _BYTES_PER_MB:.2f} MB"
