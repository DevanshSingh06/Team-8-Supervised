"""Load and validate labeled achievement text data."""

from pathlib import Path

import pandas as pd

SUPPORTED_CATEGORIES = (
    "Hackathon",
    "Competition",
    "Research Publication",
    "Patent",
    "Certification",
    "Internship",
    "Project",
    "Workshop",
    "Sports/Cultural",
    "Other",
)
REQUIRED_COLUMNS = ("text", "category")


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a labeled CSV and validate its columns and category labels."""
    dataset = pd.read_csv(path)
    if tuple(dataset.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Expected CSV columns {REQUIRED_COLUMNS}, got {tuple(dataset.columns)}."
        )
    if dataset.empty:
        raise ValueError("The dataset must contain at least one row.")
    if dataset[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("The text and category columns must not contain missing values.")
    if dataset["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Achievement text must not be blank.")
    if dataset["category"].astype(str).str.strip().eq("").any():
        raise ValueError("Category labels must not be blank.")

    unknown_categories = sorted(set(dataset["category"]) - set(SUPPORTED_CATEGORIES))
    if unknown_categories:
        raise ValueError(f"Unsupported categories found: {unknown_categories}.")

    return dataset
