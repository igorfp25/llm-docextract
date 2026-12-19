"""PDF inspection and rendering, backed by pypdfium2 (Apache-2.0 or BSD-3-Clause).

PDFium is not thread-safe: two threads using it at once can corrupt memory and
crash the process. The functions here hold a module-wide lock while they use
it, so extractions can run in several threads, with their PDF work done one at
a time. Other code in the same process must not use pypdfium2 concurrently.
"""

import io
import logging
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final

import pypdfium2 as pdfium

from llm_docextract.exceptions import ConfigurationError, DocumentProcessingError

logger = logging.getLogger(__name__)

# A PDF sets its own page size, so a file of a few hundred bytes can describe a
# page that needs gigabytes of memory to render. Pages are rendered at a lower
# scale when needed to stay within this many pixels. Pages up to A3 stay below
# it even at the highest scale the settings allow (4.0).
MAX_RENDERED_PIXELS: Final = 4096 * 4096

_PDFIUM_LOCK: Final = threading.Lock()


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
    with _PDFIUM_LOCK, _open_pdf(content) as pdf:
        return len(pdf)


def render_pdf_pages(content: bytes, *, scale: float = 2.0) -> list[bytes]:
    """Render every page of a PDF to a PNG image.

    This is a visual conversion for vision models, not OCR or text extraction.
    A page that would exceed `MAX_RENDERED_PIXELS` at ``scale`` is rendered at
    the largest scale that fits, and a warning is logged.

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

    with _PDFIUM_LOCK, _open_pdf(content) as pdf:
        return [_render_page(pdf, index, scale) for index in range(len(pdf))]


def _render_page(pdf: Any, index: int, scale: float) -> bytes:
    """Render one page to PNG bytes, releasing PDFium resources afterwards."""
    page = pdf[index]

    try:
        width, height = page.get_size()
        page_scale = _fit_scale(width, height, scale)
        if page_scale < scale:
            logger.warning(
                "Page %d is %.0f x %.0f points; rendering it at scale %.2f "
                "instead of %.2f to stay within %d pixels.",
                index + 1,
                width,
                height,
                page_scale,
                scale,
                MAX_RENDERED_PIXELS,
            )

        bitmap = page.render(scale=page_scale)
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


def _fit_scale(width: float, height: float, scale: float) -> float:
    """Return ``scale``, lowered if needed so the page fits the pixel limit.

    Args:
        width: Page width in points.
        height: Page height in points.
        scale: Requested zoom factor.
    """
    if width * height * scale * scale <= MAX_RENDERED_PIXELS:
        return scale
    return math.sqrt(MAX_RENDERED_PIXELS / (width * height))
