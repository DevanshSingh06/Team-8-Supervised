"""Train, compare, evaluate, and save achievement text classifiers."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from achievement_platform.dataset.loader import REQUIRED_COLUMNS, SUPPORTED_CATEGORIES
from src.ml.evaluate import evaluate_predictions
from src.ml.preprocessing import normalize_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "achievements_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "achievement_classifier.joblib"
REPORT_PATH = PROJECT_ROOT / "models" / "evaluation_report.json"
RANDOM_STATE = 42
TEST_SIZE = 0.2
SENTENCE_TRANSFORMER_NAME = "all-MiniLM-L6-v2"


class SentenceTransformerEncoder(BaseEstimator, TransformerMixin):
    """Optional sklearn transformer backed by a pretrained sentence encoder."""

    def __init__(self, model_name: str = SENTENCE_TRANSFORMER_NAME) -> None:
        self.model_name = model_name

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[int] | None = None,
    ) -> SentenceTransformerEncoder:
        from sentence_transformers import SentenceTransformer

        self.model_ = SentenceTransformer(self.model_name)
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("The sentence encoder must be fitted before transform.")
        return self.model_.encode(
            list(texts),
            convert_to_numpy=True,
            show_progress_bar=False,
        )


def load_training_data(path: str | Path = DATASET_PATH) -> tuple[pd.Series, pd.Series]:
    """Load and strictly validate the labeled dataset before splitting."""
    dataset = pd.read_csv(path)
    if tuple(dataset.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"Expected CSV columns {REQUIRED_COLUMNS}, got {tuple(dataset.columns)}.")
    if dataset.empty:
        raise ValueError("The training dataset must contain at least one row.")
    if dataset[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Training text and category values must not be missing.")
    if not dataset["text"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Every achievement description must be text.")
    if not dataset["category"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Every achievement category must be a string.")

    normalized_text = dataset["text"].map(normalize_text)
    if normalized_text.eq("").any():
        raise ValueError("Training descriptions must not be blank after normalization.")
    if normalized_text.duplicated().any():
        raise ValueError("Training descriptions must be unique after normalization.")

    observed_categories = set(dataset["category"])
    expected_categories = set(SUPPORTED_CATEGORIES)
    if observed_categories != expected_categories:
        raise ValueError(
            "Dataset categories do not match the required category set. "
            f"Missing: {sorted(expected_categories - observed_categories)}; "
            f"unexpected: {sorted(observed_categories - expected_categories)}."
        )
    return dataset["text"], dataset["category"]


def split_dataset(
    texts: pd.Series,
    categories: pd.Series,
) -> tuple[pd.Series, pd.Series, np.ndarray, np.ndarray, LabelEncoder]:
    """Encode labels and make a reproducible stratified train/test split."""
    label_encoder = LabelEncoder().fit(list(SUPPORTED_CATEGORIES))
    encoded_labels = label_encoder.transform(categories)
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        encoded_labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=encoded_labels,
    )
    return x_train, x_test, y_train, y_test, label_encoder


def build_tfidf_pipeline(classifier: Any) -> Pipeline:
    """Build a pipeline so TF-IDF learns vocabulary only from training text."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    lowercase=False,
                    ngram_range=(1, 2),
                    stop_words="english",
                ),
            ),
            ("classifier", classifier),
        ]
    )


def _sentence_transformers_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def train_and_evaluate() -> dict[str, Any]:
    """Train candidate classifiers and save the best real test-set result."""
    texts, categories = load_training_data()
    x_train, x_test, y_train, y_test, label_encoder = split_dataset(texts, categories)

    candidates: list[tuple[str, Pipeline]] = [
        (
            "tfidf_logistic_regression",
            build_tfidf_pipeline(
                LogisticRegression(C=5.0, max_iter=1000, random_state=RANDOM_STATE)
            ),
        ),
        (
            "tfidf_calibrated_linear_svc",
            build_tfidf_pipeline(
                CalibratedClassifierCV(
                    estimator=LinearSVC(random_state=RANDOM_STATE),
                    method="sigmoid",
                    cv=5,
                    ensemble=False,
                )
            ),
        ),
    ]
    if _sentence_transformers_available():
        candidates.append(
            (
                "sentence_transformer_logistic_regression",
                Pipeline(
                    [
                        ("embedding", SentenceTransformerEncoder()),
                        (
                            "classifier",
                            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                        ),
                    ]
                ),
            )
        )
    else:
        print(
            "Skipping Sentence Transformer evaluation: sentence_transformers "
            "is not installed in the active Python environment."
        )

    trained_models: dict[str, Pipeline] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    for model_name, model in candidates:
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        metrics = evaluate_predictions(
            model_name,
            y_test,
            predictions,
            label_encoder.classes_,
        )
        trained_models[model_name] = model
        evaluations[model_name] = metrics

    selected_name = max(
        evaluations,
        key=lambda name: evaluations[name]["weighted_f1"],
    )
    best_model = trained_models[selected_name]
    split_metadata = {
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified": True,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
    }
    report: dict[str, Any] = {
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "dataset_rows": len(texts),
        "dataset_note": "Synthetic examples; held-out metrics are not a population estimate.",
        "split": split_metadata,
        "class_order": list(label_encoder.classes_),
        "selected_model": selected_name,
        "selection_metric": "weighted_f1",
        "models": evaluations,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": selected_name,
            "label_encoder": label_encoder,
            "input_format": "non-empty achievement text string",
            "output_format": {
                "predicted_category": "string",
                "confidence": "float in [0.0, 1.0], rounded to 4 decimals",
            },
        },
        MODEL_PATH,
    )
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSelected model by held-out weighted F1: {selected_name}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved evaluation report: {REPORT_PATH}")
    return report


def main() -> None:
    train_and_evaluate()


if __name__ == "__main__":
    main()
