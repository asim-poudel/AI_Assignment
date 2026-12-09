"""Extract plain text from uploaded files."""

import io
import logging
from pathlib import PurePath
from typing import Final

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.exceptions import EmptyDocumentError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({"pdf", "txt"})


def get_file_type(filename: str) -> str:
    """Return the lowercase extension (without dot), rejecting unsupported types."""
    extension = PurePath(filename).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(f"Unsupported file type '.{extension}'. Allowed: .pdf, .txt")
    return extension


def _extract_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise UnsupportedFileTypeError(f"Could not read PDF: {exc}") from exc
    return "\n\n".join(pages)


def _extract_txt(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.info("File is not valid UTF-8, falling back to latin-1")
        return content.decode("latin-1")


def extract_text(file_type: str, content: bytes) -> str:
    """Extract and lightly normalise text. Raises if nothing usable is found."""
    text = _extract_pdf(content) if file_type == "pdf" else _extract_txt(content)
    text = text.replace("\r\n", "\n").replace("\x00", "").strip()
    if not text:
        raise EmptyDocumentError(
            "No extractable text found (scanned/image-only PDFs are not supported)."
        )
    return text
