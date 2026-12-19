"""Load documents from the local filesystem."""

from pathlib import Path

from llm_docextract.documents.models import DocumentInput, mime_type_from_filename
from llm_docextract.documents.validation import ensure_within_size_limit
from llm_docextract.exceptions import DocumentNotFoundError, DocumentProcessingError


def load_document(
    path: str | Path,
    *,
    mime_type: str | None = None,
    max_size_bytes: int | None = None,
) -> DocumentInput:
    """Load a local file as a `DocumentInput`.

    When a size limit is given, it is checked against the file metadata before
    the file is read, so an oversized file is never loaded into memory.

    Args:
        path: Path of the file to load.
        mime_type: MIME type to use instead of detecting it from the extension.
        max_size_bytes: Optional maximum file size in bytes.

    Returns:
        The loaded document.

    Raises:
        DocumentNotFoundError: If the path is not an existing file.
        DocumentLimitError: If the file exceeds ``max_size_bytes``.
        DocumentProcessingError: If the file cannot be read or is empty.
        UnsupportedDocumentError: If the type is unsupported or does not match
            the file content.
    """
    file_path = Path(path)

    if not file_path.is_file():
        raise DocumentNotFoundError(f"Document not found: {file_path}")

    resolved_mime_type = mime_type or mime_type_from_filename(file_path.name)

    if max_size_bytes is not None:
        ensure_within_size_limit(file_path.stat().st_size, max_size_bytes)

    try:
        content = file_path.read_bytes()
    except OSError as exc:
        raise DocumentProcessingError(f"Could not read document: {file_path}") from exc

    return DocumentInput(
        content=content,
        filename=file_path.name,
        mime_type=resolved_mime_type,
    )
