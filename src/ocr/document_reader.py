"""PDF text extraction with OCR fallback for scanned pages."""

from pathlib import Path

import pymupdf as fitz

from src.ocr.image_reader import (
    InvalidDocumentError,
    OCRUnavailableError,
    read_image,
)


def _read_content(source: bytes | str | Path) -> bytes:
    if isinstance(source, bytes):
        content = source
    else:
        try:
            content = Path(source).read_bytes()
        except OSError as error:
            raise InvalidDocumentError("The uploaded PDF could not be read.") from error
    if not content:
        raise InvalidDocumentError("The uploaded PDF is empty.")
    return content


def read_pdf(source: bytes | str | Path) -> str:
    """Extract embedded PDF text and OCR pages without a text layer."""
    pages: list[str] = []
    content = _read_content(source)
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            for page in document:
                page_text = page.get_text().strip()
                if not page_text:
                    image_bytes = page.get_pixmap(dpi=200, alpha=False).tobytes("png")
                    page_text = read_image(image_bytes).strip()
                if page_text:
                    pages.append(page_text)
    except OCRUnavailableError:
        raise
    except (fitz.FileDataError, RuntimeError, ValueError) as error:
        raise InvalidDocumentError("The uploaded PDF could not be opened.") from error
    return "\n\n".join(pages)
