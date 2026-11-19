"""Basic text normalization for achievement descriptions."""

import re


def preprocess_text(text: str) -> str:
    """Trim, normalize whitespace, and case-fold text without removing terms."""
    if not isinstance(text, str):
        raise TypeError("Achievement text must be a string.")
    return re.sub(r"\s+", " ", text).strip().casefold()
