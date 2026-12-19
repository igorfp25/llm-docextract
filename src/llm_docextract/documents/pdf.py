"""PDF inspection and rendering, backed by pypdfium2 (Apache-2.0 or BSD-3-Clause).

PDFium is not thread-safe, so these functions should not run concurrently in
several threads of the same process.
"""

import io
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pypdfium2 as pdfium

from llm_docextract.exceptions import ConfigurationError, DocumentProcessingError


@contextmanager
def _open_pdf(content: bytes) -> Iterator[Any]:
    """Open a PDF held in memory and translate PDFium errors.

    Raises:
        DocumentProcessingError: If the PDF is password-protected, unreadable
            or has no pages.
    """
    try:
        pdf = pdfium.PdfDocument(content)
    except pdfium.PdfiumError as exc:
        if getattr(exc, "err_code", None) == pdfium.raw.FPDF_ERR_PASSWORD:
            raise DocumentProcessingError(
                "Password-protected PDFs are not supported."
            ) from exc
        raise DocumentProcessingError("The document is not a readable PDF.") from exc

    try:
        if len(pdf) == 0:
            raise DocumentProcessingError("The PDF contains no pages.")
        yield pdf
    finally:
        pdf.close()


def count_pdf_pages(content: bytes) -> int:
    """Return the number of pages in a PDF.

    Raises:
        DocumentProcessingError: If the PDF cannot be opened or has no pages.
    """
    with _open_pdf(content) as pdf:
        return len(pdf)


def render_pdf_pages(content: bytes, *, scale: float = 2.0) -> list[bytes]:
    """Render every page of a PDF to a PNG image.

    This is a visual conversion for vision models, not OCR or text extraction.

    Args:
        content: PDF bytes.
        scale: Zoom factor; 1.0 renders at 72 DPI, 2.0 at 144 DPI.

    Returns:
        One PNG image per page, in page order.

    Raises:
        ConfigurationError: If ``scale`` is not positive.
        DocumentProcessingError: If the PDF cannot be opened or rendered.
    """
    if scale <= 0:
        raise ConfigurationError("scale must be greater than zero.")

    with _open_pdf(content) as pdf:
        return [_render_page(pdf, index, scale) for index in range(len(pdf))]


def _render_page(pdf: Any, index: int, scale: float) -> bytes:
    """Render one page to PNG bytes, releasing PDFium resources afterwards."""
    page = pdf[index]

    try:
        bitmap = page.render(scale=scale)
        try:
            buffer = io.BytesIO()
            bitmap.to_pil().save(buffer, format="PNG")
            return buffer.getvalue()
        finally:
            bitmap.close()

    except Exception as exc:
        # Normalize PDFium and Pillow failures into the documented error type.
        raise DocumentProcessingError(
            f"Could not render page {index + 1} of the PDF."
        ) from exc

    finally:
        page.close()
