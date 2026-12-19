"""Tests for document limit and structure checks."""

import pytest

from llm_docextract.documents import validation
from llm_docextract.documents.models import DocumentInput
from llm_docextract.documents.validation import (
    ensure_within_size_limit,
    validate_document,
)
from llm_docextract.exceptions import (
    ConfigurationError,
    DocumentLimitError,
    DocumentProcessingError,
)
from tests.helpers import make_pdf, pdf_document, png_document

MAX_SIZE_BYTES = 1024 * 1024
MAX_PAGES = 3


def fail_if_called(content: bytes) -> int:
    raise AssertionError("the PDF must not be opened")


def test_accepts_a_pdf_within_limits() -> None:
    validate_document(
        pdf_document(pages=MAX_PAGES),
        max_size_bytes=MAX_SIZE_BYTES,
        max_pdf_pages=MAX_PAGES,
    )


def test_accepts_a_document_exactly_at_the_size_limit() -> None:
    document = pdf_document()

    validate_document(
        document,
        max_size_bytes=document.size_bytes,
        max_pdf_pages=MAX_PAGES,
    )


def test_rejects_a_document_over_the_size_limit() -> None:
    document = pdf_document()

    with pytest.raises(DocumentLimitError, match="exceeds the maximum permitted size"):
        validate_document(
            document,
            max_size_bytes=document.size_bytes - 1,
            max_pdf_pages=MAX_PAGES,
        )


def test_rejects_a_pdf_over_the_page_limit() -> None:
    with pytest.raises(DocumentLimitError, match="has 4 pages"):
        validate_document(
            pdf_document(pages=4),
            max_size_bytes=MAX_SIZE_BYTES,
            max_pdf_pages=MAX_PAGES,
        )


def test_checks_the_size_before_opening_the_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(validation, "count_pdf_pages", fail_if_called)

    with pytest.raises(DocumentLimitError):
        validate_document(pdf_document(), max_size_bytes=10, max_pdf_pages=MAX_PAGES)


def test_does_not_open_images_as_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validation, "count_pdf_pages", fail_if_called)

    validate_document(
        png_document(),
        max_size_bytes=MAX_SIZE_BYTES,
        max_pdf_pages=MAX_PAGES,
    )


def test_rejects_a_password_protected_pdf() -> None:
    document = DocumentInput(
        content=make_pdf(password="secret"),
        filename="locked.pdf",
        mime_type="application/pdf",
    )

    with pytest.raises(DocumentProcessingError, match="Password-protected"):
        validate_document(
            document,
            max_size_bytes=MAX_SIZE_BYTES,
            max_pdf_pages=MAX_PAGES,
        )


def test_rejects_a_corrupt_pdf() -> None:
    document = DocumentInput(
        content=b"%PDF-1.7\nthis is not a real PDF body",
        filename="corrupt.pdf",
        mime_type="application/pdf",
    )

    with pytest.raises(DocumentProcessingError, match="not a readable PDF"):
        validate_document(
            document,
            max_size_bytes=MAX_SIZE_BYTES,
            max_pdf_pages=MAX_PAGES,
        )


@pytest.mark.parametrize(
    ("max_size_bytes", "max_pdf_pages", "message"),
    [
        (0, MAX_PAGES, "max_size_bytes"),
        (-1, MAX_PAGES, "max_size_bytes"),
        (MAX_SIZE_BYTES, 0, "max_pdf_pages"),
        (MAX_SIZE_BYTES, -1, "max_pdf_pages"),
    ],
)
def test_rejects_limits_that_are_not_positive(
    max_size_bytes: int,
    max_pdf_pages: int,
    message: str,
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        validate_document(
            pdf_document(),
            max_size_bytes=max_size_bytes,
            max_pdf_pages=max_pdf_pages,
        )


def test_size_check_reports_megabytes() -> None:
    with pytest.raises(DocumentLimitError, match=r"3\.00 MB exceeds .* 2\.00 MB"):
        ensure_within_size_limit(3 * 1024 * 1024, 2 * 1024 * 1024)
