"""Dataset inspection and text preparation for achievement classification."""

from dataclasses import dataclass
import re
from typing import Any

import pandas as pd

from achievement_platform.dataset.loader import REQUIRED_COLUMNS, SUPPORTED_CATEGORIES


@dataclass(frozen=True)
class PreprocessingReport:
    """Counts of rows removed while preparing a labeled dataset."""

    input_rows: int
    dropped_missing_or_blank: int
    dropped_duplicates: int
    output_rows: int


@dataclass(frozen=True)
class PreprocessingResult:
    """Prepared text/category data and an auditable cleaning summary."""

    data: pd.DataFrame
    report: PreprocessingReport


def normalize_text(text: str) -> str:
    """Lowercase text, replace punctuation with spaces, and normalize whitespace."""
    if not isinstance(text, str):
        raise TypeError("Achievement text must be a string.")
    text = re.sub(r"[\W_]+", " ", text.casefold(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def inspect_dataset(dataset: pd.DataFrame) -> dict[str, Any]:
    """Summarize dataset shape, missing values, labels, and text lengths."""
    missing_columns = set(REQUIRED_COLUMNS) - set(dataset.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}.")

    text = dataset["text"].dropna()
    text_lengths = text.map(
        lambda value: len(value) if isinstance(value, str) else None
    ).dropna()
    return {
        "row_count": len(dataset),
        "columns": list(dataset.columns),
        "missing_values": {
            column: int(dataset[column].isna().sum()) for column in REQUIRED_COLUMNS
        },
        "exact_duplicate_rows": int(dataset.duplicated(list(REQUIRED_COLUMNS)).sum()),
        "category_counts": {
            str(category): int(count)
            for category, count in dataset["category"].value_counts(dropna=False).items()
        },
        "text_character_lengths": {
            "minimum": int(text_lengths.min()) if not text_lengths.empty else None,
            "median": float(text_lengths.median()) if not text_lengths.empty else None,
            "maximum": int(text_lengths.max()) if not text_lengths.empty else None,
        },
    }


def preprocess_dataset(dataset: pd.DataFrame) -> PreprocessingResult:
    """Clean text/category rows, remove duplicates, and report removals.

    Rows with missing or blank text/labels are excluded. Identical normalized
    text carrying different labels is rejected rather than silently assigned
    an arbitrary target.
    """
    missing_columns = set(REQUIRED_COLUMNS) - set(dataset.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}.")

    prepared = dataset.loc[:, list(REQUIRED_COLUMNS)].copy()
    input_rows = len(prepared)
    prepared = prepared.dropna(subset=list(REQUIRED_COLUMNS))

    for column in REQUIRED_COLUMNS:
        non_string_rows = ~prepared[column].map(lambda value: isinstance(value, str))
        if non_string_rows.any():
            raise TypeError(f"All values in '{column}' must be strings.")

    prepared["text"] = prepared["text"].map(normalize_text)
    prepared["category"] = prepared["category"].str.strip()
    nonblank = prepared["text"].ne("") & prepared["category"].ne("")
    prepared = prepared.loc[nonblank].copy()
    dropped_missing_or_blank = input_rows - len(prepared)
    if prepared.empty:
        raise ValueError("No rows with non-empty text and category remain after cleaning.")

    unknown_categories = sorted(set(prepared["category"]) - set(SUPPORTED_CATEGORIES))
    if unknown_categories:
        raise ValueError(f"Unsupported categories found: {unknown_categories}.")

    conflicting_labels = (
        prepared.groupby("text")["category"].nunique().loc[lambda counts: counts > 1]
    )
    if not conflicting_labels.empty:
        raise ValueError(
            "The same normalized achievement text has conflicting category labels."
        )

    before_deduplication = len(prepared)
    prepared = prepared.drop_duplicates(subset=list(REQUIRED_COLUMNS), keep="first")
    dropped_duplicates = before_deduplication - len(prepared)
    prepared = prepared.reset_index(drop=True)

    report = PreprocessingReport(
        input_rows=input_rows,
        dropped_missing_or_blank=dropped_missing_or_blank,
        dropped_duplicates=dropped_duplicates,
        output_rows=len(prepared),
    )
    return PreprocessingResult(data=prepared, report=report)
