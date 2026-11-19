"""Extract text from image files and PDF documents."""

from io import BytesIO
from pathlib import Path

import fitz
from PIL import Image
import pytesseract


def extract_text_from_image(path: str | Path) -> str:
    """Run Tesseract OCR on an image file."""
    with Image.open(path) as image:
        return pytesseract.image_to_string(image)


def extract_text_from_pdf(path: str | Path) -> str:
    """Read PDF text, using OCR on pages that have no embedded text."""
    extracted_pages: list[str] = []
    with fitz.open(path) as document:
        for page in document:
            page_text = page.get_text().strip()
            if not page_text:
                pixmap = page.get_pixmap(dpi=200)
                image = Image.open(BytesIO(pixmap.tobytes("png")))
                page_text = pytesseract.image_to_string(image).strip()
            if page_text:
                extracted_pages.append(page_text)
    return "\n\n".join(extracted_pages)
