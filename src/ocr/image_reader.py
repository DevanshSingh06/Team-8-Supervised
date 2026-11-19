"""Tesseract OCR for supported image uploads."""

from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError
import pytesseract


class InvalidDocumentError(ValueError):
    """Raised when an uploaded document cannot be decoded."""


class OCRUnavailableError(RuntimeError):
    """Raised when the Tesseract executable cannot perform OCR."""


MAX_IMAGE_PIXELS = 20_000_000


def _read_content(source: bytes | str | Path) -> bytes:
    if isinstance(source, bytes):
        content = source
    else:
        try:
            content = Path(source).read_bytes()
        except OSError as error:
            raise InvalidDocumentError("The uploaded image could not be read.") from error
    if not content:
        raise InvalidDocumentError("The uploaded image is empty.")
    return content


def read_image(source: bytes | str | Path) -> str:
    """Extract text from PNG or JPEG bytes/files using Tesseract."""
    content = _read_content(source)
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise InvalidDocumentError("Only PNG and JPEG images are supported.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidDocumentError("Image dimensions exceed the supported limit.")
            image.load()
            return pytesseract.image_to_string(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidDocumentError("The uploaded image could not be decoded.") from error
    except pytesseract.TesseractNotFoundError as error:
        raise OCRUnavailableError(
            "Tesseract OCR is not installed or is not available on PATH."
        ) from error
    except pytesseract.TesseractError as error:
        raise OCRUnavailableError("Tesseract OCR could not process the uploaded image.") from error
