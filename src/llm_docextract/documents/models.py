"""The document value object passed through the extraction pipeline."""

from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Final

from llm_docextract.exceptions import DocumentProcessingError, UnsupportedDocumentError

PDF_MIME_TYPE: Final = "application/pdf"

# An explicit mapping keeps type detection identical on every platform, unlike
# the `mimetypes` module, which reads the Windows registry or /etc/mime.types.
EXTENSION_MIME_TYPES: Final[dict[str, str]] = {
    ".pdf": PDF_MIME_TYPE,
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

SUPPORTED_MIME_TYPES: Final = frozenset(EXTENSION_MIME_TYPES.values())

# PDF readers accept a header that is preceded by up to 1 KB of other bytes.
_PDF_HEADER_SEARCH_WINDOW: Final = 1024


def mime_type_from_filename(filename: str) -> str:
    """Return the MIME type for a filename based on its extension.

    Raises:
        UnsupportedDocumentError: If the extension is not supported.
    """
    suffix = PurePath(filename).suffix.lower()

    try:
        return EXTENSION_MIME_TYPES[suffix]
    except KeyError:
        supported = ", ".join(sorted(EXTENSION_MIME_TYPES))
        raise UnsupportedDocumentError(
            f"Unsupported file extension {suffix or '(none)'!r}. "
            f"Supported extensions: {supported}."
        ) from None


def content_matches_mime_type(content: bytes, mime_type: str) -> bool:
    """Return whether the content starts with the signature of the MIME type.

    Checking the leading "magic bytes" rejects mislabelled or spoofed files
    before they reach a parser or an LLM provider.
    """
    if mime_type == PDF_MIME_TYPE:
        return b"%PDF-" in content[:_PDF_HEADER_SEARCH_WINDOW]

    if mime_type == "image/png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")

    if mime_type == "image/jpeg":
        return content.startswith(b"\xff\xd8\xff")

    if mime_type == "image/webp":
        return content[:4] == b"RIFF" and content[8:12] == b"WEBP"

    return False


@dataclass(frozen=True, slots=True)
class DocumentInput:
    """Immutable document submitted for extraction.

    Holding the document as bytes decouples extraction from where the file
    came from: a local path, an e-mail attachment, an API upload or a queue.

    Attributes:
        content: Raw document bytes. Excluded from ``repr`` so that document
            data never appears in logs, tracebacks or test failure output.
        filename: Original file name, used for identification only.
        mime_type: One of `SUPPORTED_MIME_TYPES`. It must match the content.

    Raises:
        DocumentProcessingError: If the content or filename is empty.
        UnsupportedDocumentError: If the MIME type is unsupported or does not
            match the content.
    """

    content: bytes = field(repr=False)
    filename: str
    mime_type: str

    def __post_init__(self) -> None:
        if not self.content:
            raise DocumentProcessingError("Document content cannot be empty.")

        if not self.filename.strip():
            raise DocumentProcessingError("Document filename cannot be empty.")

        if self.mime_type not in SUPPORTED_MIME_TYPES:
            raise UnsupportedDocumentError(
                f"Unsupported document type {self.mime_type!r}."
            )

        if not content_matches_mime_type(self.content, self.mime_type):
            raise UnsupportedDocumentError(
                f"Document content does not match its declared type {self.mime_type!r}."
            )

    @property
    def size_bytes(self) -> int:
        """Return the document size in bytes."""
        return len(self.content)
