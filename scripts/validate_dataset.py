"""Validate the sample achievement dataset and report its label distribution."""

import argparse
from pathlib import Path

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES, load_dataset

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "sample_achievements.csv"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to a labeled CSV (default: data/sample_achievements.csv).",
    )
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    counts = dataset["category"].value_counts()
    missing_categories = sorted(set(SUPPORTED_CATEGORIES) - set(counts.index))
    if missing_categories:
        raise ValueError(f"Dataset is missing categories: {missing_categories}.")

    print(f"Dataset is valid: {len(dataset)} rows, {len(counts)} categories.")
    for category in SUPPORTED_CATEGORIES:
        print(f"{category}: {counts[category]}")


if __name__ == "__main__":
    main()
