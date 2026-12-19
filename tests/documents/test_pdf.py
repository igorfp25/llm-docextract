"""Tests for PDF inspection and rendering."""

import io
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
from PIL import Image

from llm_docextract.documents import pdf as pdf_module
from llm_docextract.documents.pdf import (
    MAX_RENDERED_PIXELS,
    count_pdf_pages,
    render_pdf_pages,
)
from llm_docextract.exceptions import ConfigurationError, DocumentProcessingError
from tests.helpers import make_pdf

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
INVOICE_PATH = Path(__file__).parents[1] / "fixtures" / "synthetic_invoice.pdf"


def test_counts_pages() -> None:
    assert count_pdf_pages(make_pdf(pages=3)) == 3


def test_renders_one_png_per_page() -> None:
    images = render_pdf_pages(make_pdf(pages=2), scale=1.0)

    assert len(images) == 2
    assert all(image.startswith(PNG_SIGNATURE) for image in images)


def test_scale_sets_the_resolution(caplog: pytest.LogCaptureFixture) -> None:
    [image] = render_pdf_pages(make_pdf(width=100, height=50), scale=2.0)

    with Image.open(io.BytesIO(image)) as rendered:
        assert rendered.size == (200, 100)
    assert "rendering it at scale" not in caplog.text


def test_large_pages_are_rendered_within_the_pixel_limit(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(pdf_module, "MAX_RENDERED_PIXELS", 10_000)

    [image] = render_pdf_pages(make_pdf(width=200, height=100), scale=2.0)

    # The scale drops to sqrt(10_000 / (200 * 100)), about 0.707; PDFium rounds up.
    with Image.open(io.BytesIO(image)) as rendered:
        assert rendered.size == (142, 71)
    assert "Page 1 is 200 x 100 points" in caplog.text


def test_pixel_limit_leaves_a3_pages_at_the_highest_scale() -> None:
    # The settings allow a scale of up to 4.0.
    a3_width, a3_height = 841.89, 1190.55

    assert math.ceil(a3_width * 4) * math.ceil(a3_height * 4) <= MAX_RENDERED_PIXELS


def test_pdfium_is_used_only_while_holding_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: list[bool] = []
    open_document = pdfium.PdfDocument

    def open_and_check(content: bytes) -> Any:
        held.append(pdf_module._PDFIUM_LOCK.locked())
        return open_document(content)

    monkeypatch.setattr(pdfium, "PdfDocument", open_and_check)

    count_pdf_pages(make_pdf())
    render_pdf_pages(make_pdf(), scale=0.5)

    assert held == [True, True]
    assert not pdf_module._PDFIUM_LOCK.locked()


def test_pdfs_can_be_processed_from_several_threads() -> None:
    # PDFium is not thread-safe: without the lock, this crashes the process.
    content = INVOICE_PATH.read_bytes()

    def process(_: int) -> tuple[int, int]:
        return count_pdf_pages(content), len(render_pdf_pages(content, scale=0.5))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(process, range(32)))

    assert results == [(1, 1)] * 32


@pytest.mark.parametrize("scale", [0, -1.5])
def test_rejects_a_scale_that_is_not_positive(scale: float) -> None:
    with pytest.raises(ConfigurationError, match="scale"):
        render_pdf_pages(make_pdf(), scale=scale)


def test_rejects_a_password_protected_pdf() -> None:
    locked = make_pdf(password="secret")

    with pytest.raises(DocumentProcessingError, match="Password-protected"):
        count_pdf_pages(locked)

    with pytest.raises(DocumentProcessingError, match="Password-protected"):
        render_pdf_pages(locked)


def test_rejects_unreadable_content() -> None:
    with pytest.raises(DocumentProcessingError, match="not a readable PDF"):
        count_pdf_pages(b"%PDF-1.7 truncated")


def test_rejects_a_pdf_without_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []

    class EmptyPdf:
        def __len__(self) -> int:
            return 0

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(pdfium, "PdfDocument", lambda content: EmptyPdf())

    with pytest.raises(DocumentProcessingError, match="no pages"):
        count_pdf_pages(make_pdf())

    assert closed == [True]


def test_render_failures_name_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_render(self: object, **options: object) -> None:
        raise RuntimeError("renderer crashed")

    monkeypatch.setattr(pdfium.PdfPage, "render", fail_render)

    with pytest.raises(DocumentProcessingError, match="page 1"):
        render_pdf_pages(make_pdf())
