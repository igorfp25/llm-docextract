"""Tests for PDF inspection and rendering."""

import io

import pypdfium2 as pdfium
import pytest
from PIL import Image

from llm_docextract.documents.pdf import count_pdf_pages, render_pdf_pages
from llm_docextract.exceptions import ConfigurationError, DocumentProcessingError
from tests.helpers import make_pdf

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_counts_pages() -> None:
    assert count_pdf_pages(make_pdf(pages=3)) == 3


def test_renders_one_png_per_page() -> None:
    images = render_pdf_pages(make_pdf(pages=2), scale=1.0)

    assert len(images) == 2
    assert all(image.startswith(PNG_SIGNATURE) for image in images)


def test_scale_sets_the_resolution() -> None:
    [image] = render_pdf_pages(make_pdf(width=100, height=50), scale=2.0)

    with Image.open(io.BytesIO(image)) as rendered:
        assert rendered.size == (200, 100)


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
