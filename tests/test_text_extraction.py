import pytest

from app.core.exceptions import EmptyDocumentError, UnsupportedFileTypeError
from app.services.text_extraction import extract_text, get_file_type


def test_txt_is_decoded_and_normalised() -> None:
    assert extract_text("txt", "﻿Hello\r\nworld  ".encode()) == "Hello\nworld"


def test_non_utf8_txt_falls_back_to_latin1() -> None:
    assert extract_text("txt", "café".encode("latin-1")) == "café"


@pytest.mark.parametrize("filename", ["a.docx", "a", "a.pdf.exe"])
def test_unsupported_extensions_rejected(filename: str) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        get_file_type(filename)


def test_empty_document_rejected() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text("txt", b"   \n ")


def test_corrupt_pdf_rejected() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text("pdf", b"not really a pdf")
