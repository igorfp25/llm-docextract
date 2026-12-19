"""Tests for the document value object and type detection."""

import pytest

from llm_docextract.documents.models import (
    SUPPORTED_MIME_TYPES,
    DocumentInput,
    content_matches_mime_type,
    mime_type_from_filename,
)
from llm_docextract.exceptions import DocumentProcessingError, UnsupportedDocumentError
from tests.helpers import JPEG_BYTES, WEBP_BYTES, make_pdf, make_png

SAMPLES = {
    "application/pdf": make_pdf(),
    "image/png": make_png(),
    "image/jpeg": JPEG_BYTES,
    "image/webp": WEBP_BYTES,
}


def test_every_supported_type_has_a_sample() -> None:
    assert set(SAMPLES) == SUPPORTED_MIME_TYPES


@pytest.mark.parametrize("mime_type", sorted(SAMPLES))
def test_accepts_supported_types_with_matching_content(mime_type: str) -> None:
    document = DocumentInput(
        content=SAMPLES[mime_type],
        filename="document",
        mime_type=mime_type,
    )

    assert document.mime_type == mime_type
    assert document.size_bytes == len(SAMPLES[mime_type])


def test_repr_leaves_out_the_content() -> None:
    document = DocumentInput(
        content=make_pdf(),
        filename="invoice.pdf",
        mime_type="application/pdf",
    )

    assert "content" not in repr(document)
    assert "invoice.pdf" in repr(document)


def test_rejects_empty_content() -> None:
    with pytest.raises(DocumentProcessingError, match="content cannot be empty"):
        DocumentInput(content=b"", filename="empty.pdf", mime_type="application/pdf")


def test_rejects_blank_filename() -> None:
    with pytest.raises(DocumentProcessingError, match="filename cannot be empty"):
        DocumentInput(content=make_pdf(), filename="  ", mime_type="application/pdf")


def test_rejects_unsupported_type() -> None:
    with pytest.raises(UnsupportedDocumentError, match="text/plain"):
        DocumentInput(content=b"hello", filename="notes.txt", mime_type="text/plain")


@pytest.mark.parametrize(
    ("content", "mime_type"),
    [
        (make_png(), "application/pdf"),
        (make_pdf(), "image/png"),
        (b"GIF89a\x01\x00\x01\x00", "image/jpeg"),
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", "image/webp"),
    ],
)
def test_rejects_content_that_does_not_match_the_type(
    content: bytes,
    mime_type: str,
) -> None:
    with pytest.raises(UnsupportedDocumentError, match="does not match"):
        DocumentInput(content=content, filename="document", mime_type=mime_type)


def test_pdf_header_may_follow_leading_bytes() -> None:
    DocumentInput(
        content=b"\x00" * 100 + make_pdf(),
        filename="prefixed.pdf",
        mime_type="application/pdf",
    )

    with pytest.raises(UnsupportedDocumentError):
        DocumentInput(
            content=b"\x00" * 1024 + make_pdf(),
            filename="prefixed.pdf",
            mime_type="application/pdf",
        )


def test_unknown_types_never_match() -> None:
    assert not content_matches_mime_type(b"%PDF-1.7", "text/plain")


@pytest.mark.parametrize(
    ("filename", "mime_type"),
    [
        ("invoice.pdf", "application/pdf"),
        ("INVOICE.PDF", "application/pdf"),
        ("scan.png", "image/png"),
        ("photo.jpg", "image/jpeg"),
        ("photo.JPEG", "image/jpeg"),
        ("receipt.webp", "image/webp"),
    ],
)
def test_detects_type_from_extension(filename: str, mime_type: str) -> None:
    assert mime_type_from_filename(filename) == mime_type


@pytest.mark.parametrize("filename", ["notes.txt", "archive.pdf.zip", "README"])
def test_rejects_unsupported_extensions(filename: str) -> None:
    with pytest.raises(UnsupportedDocumentError, match="Supported extensions"):
        mime_type_from_filename(filename)
