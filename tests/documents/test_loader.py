"""Tests for loading documents from the filesystem."""

from pathlib import Path

import pytest

from llm_docextract.documents.loader import load_document
from llm_docextract.exceptions import (
    DocumentLimitError,
    DocumentNotFoundError,
    DocumentProcessingError,
    UnsupportedDocumentError,
)
from tests.helpers import make_pdf, make_png


@pytest.fixture
def pdf_path(tmp_path: Path) -> Path:
    path = tmp_path / "invoice.PDF"
    path.write_bytes(make_pdf())
    return path


def test_loads_a_file_and_detects_its_type(pdf_path: Path) -> None:
    document = load_document(pdf_path)

    assert document.filename == "invoice.PDF"
    assert document.mime_type == "application/pdf"
    assert document.content == pdf_path.read_bytes()


def test_accepts_a_string_path(pdf_path: Path) -> None:
    assert load_document(str(pdf_path)).filename == "invoice.PDF"


def test_explicit_type_overrides_the_extension(tmp_path: Path) -> None:
    path = tmp_path / "upload.bin"
    path.write_bytes(make_png())

    assert load_document(path, mime_type="image/png").mime_type == "image/png"


def test_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentNotFoundError, match=r"missing\.pdf"):
        load_document(tmp_path / "missing.pdf")


def test_rejects_a_directory(tmp_path: Path) -> None:
    folder = tmp_path / "folder.pdf"
    folder.mkdir()

    with pytest.raises(DocumentNotFoundError):
        load_document(folder)


def test_rejects_an_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(UnsupportedDocumentError):
        load_document(path)


def test_rejects_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")

    with pytest.raises(DocumentProcessingError, match="empty"):
        load_document(path)


def test_checks_the_size_limit_before_reading(
    pdf_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_read(self: Path) -> bytes:
        raise AssertionError("an oversized file must not be read")

    monkeypatch.setattr(Path, "read_bytes", fail_read)

    with pytest.raises(DocumentLimitError):
        load_document(pdf_path, max_size_bytes=10)


def test_reports_read_failures(pdf_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(self: Path) -> bytes:
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "read_bytes", deny)

    with pytest.raises(DocumentProcessingError, match="Could not read"):
        load_document(pdf_path)
