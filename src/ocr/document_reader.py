"""PDF text extraction with OCR fallback for scanned pages."""

import pymupdf as fitz

from src.ocr.image_reader import (
    InvalidDocumentError,
    OCRUnavailableError,
    read_image,
)


def read_pdf(content: bytes) -> str:
    """Extract embedded PDF text and OCR pages without a text layer."""
    pages: list[str] = []
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            for page in document:
                page_text = page.get_text().strip()
                if not page_text:
                    image_bytes = page.get_pixmap(dpi=200, alpha=False).tobytes("png")
                    page_text = read_image(image_bytes).strip()
                if page_text:
                    pages.append(page_text)
    except fitz.FileDataError as error:
        raise InvalidDocumentError("The uploaded PDF could not be opened.") from error
    except OCRUnavailableError:
        raise
    return "\n\n".join(pages)
