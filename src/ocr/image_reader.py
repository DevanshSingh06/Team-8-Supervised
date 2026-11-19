"""Tesseract OCR for supported image uploads."""

from io import BytesIO

from PIL import Image, UnidentifiedImageError
import pytesseract


class InvalidDocumentError(ValueError):
    """Raised when an uploaded document cannot be decoded."""


class OCRUnavailableError(RuntimeError):
    """Raised when the Tesseract executable is unavailable."""


MAX_IMAGE_PIXELS = 20_000_000


def read_image(content: bytes) -> str:
    """Extract text from PNG or JPEG bytes using Tesseract."""
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise InvalidDocumentError("Only PNG and JPEG images are supported.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidDocumentError("Image dimensions exceed the supported limit.")
            image.load()
            return pytesseract.image_to_string(image)
    except UnidentifiedImageError as error:
        raise InvalidDocumentError("The uploaded image could not be decoded.") from error
    except pytesseract.TesseractNotFoundError as error:
        raise OCRUnavailableError(
            "Tesseract OCR is not installed or is not available on PATH."
        ) from error
