"""Tests for the trained achievement text-classification pipeline."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from src.ml import predict_achievement
from src.ml.predict import _load_model_artifact
from src.ml.preprocessing import normalize_text
from src.ml.train import load_training_data, split_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "achievements_dataset.csv"


class AchievementDatasetTests(unittest.TestCase):
    def test_processed_dataset_has_300_unique_balanced_rows(self) -> None:
        dataset = pd.read_csv(DATASET_PATH)

        self.assertEqual(list(dataset.columns), ["text", "category"])
        self.assertEqual(len(dataset), 300)
        self.assertFalse(dataset.isna().any().any())
        self.assertFalse(dataset["text"].duplicated().any())
        self.assertFalse(dataset["text"].map(normalize_text).duplicated().any())
        self.assertEqual(
            dataset["category"].value_counts().to_dict(),
            {category: 30 for category in SUPPORTED_CATEGORIES},
        )

    def test_split_is_stratified_and_reproducible(self) -> None:
        texts, categories = load_training_data()
        first_split = split_dataset(texts, categories)
        second_split = split_dataset(texts, categories)
        x_train, x_test, y_train, y_test, _ = first_split

        self.assertEqual(len(x_train), 240)
        self.assertEqual(len(x_test), 60)
        for class_id in range(len(SUPPORTED_CATEGORIES)):
            self.assertEqual(sum(y_train == class_id), 24)
            self.assertEqual(sum(y_test == class_id), 6)
        self.assertTrue(x_train.equals(second_split[0]))
        self.assertTrue(x_test.equals(second_split[1]))


class AchievementPredictionTests(unittest.TestCase):
    def test_prediction_has_shared_contract(self) -> None:
        result = predict_achievement(
            "Our team won the civic innovation hackathon with a multilingual transit alert prototype."
        )

        self.assertEqual(set(result), {"predicted_category", "confidence"})
        self.assertIn(result["predicted_category"], SUPPORTED_CATEGORIES)
        self.assertIsInstance(result["confidence"], float)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(result["confidence"], round(result["confidence"], 4))

    def test_realistic_examples(self) -> None:
        examples = (
            (
                "Our team won the civic innovation hackathon with a multilingual transit alert prototype.",
                "Hackathon",
            ),
            (
                "I coauthored a peer-reviewed article on urban heat patterns published in a geography journal.",
                "Research Publication",
            ),
            (
                "I passed the entry-level cloud administration exam and earned the associated credential.",
                "Certification",
            ),
        )
        for text, expected_category in examples:
            with self.subTest(expected_category=expected_category):
                result = predict_achievement(text)
                self.assertEqual(result["predicted_category"], expected_category)

    def test_invalid_inputs_raise_value_error(self) -> None:
        for text in ("", "   ", "!!!", None, 42):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "non-empty string"):
                    predict_achievement(text)

    def test_missing_model_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_path = str(Path(directory) / "missing.joblib")
            with self.assertRaisesRegex(FileNotFoundError, "python -m src.ml.train"):
                _load_model_artifact(missing_path)


if __name__ == "__main__":
    unittest.main()
