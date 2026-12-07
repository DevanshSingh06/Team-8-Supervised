"""Reusable achievement classification interface for the backend."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.ml.preprocessing import normalize_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "achievement_classifier.joblib"


@lru_cache(maxsize=2)
def _load_model_artifact(path: str) -> dict[str, Any]:
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Run `python -m src.ml.train` first."
        )
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or not {
        "model",
        "label_encoder",
    }.issubset(artifact):
        raise ValueError(f"Model artifact at {model_path} has an unsupported format.")
    return artifact


def predict_achievement(text: str) -> dict[str, str | float]:
    """Return the model's predicted category and associated confidence."""
    if not isinstance(text, str):
        raise ValueError("Achievement text must be a non-empty string.")
    cleaned_text = normalize_text(text)
    if not cleaned_text:
        raise ValueError("Achievement text must be a non-empty string.")

    artifact = _load_model_artifact(str(MODEL_PATH.resolve()))
    model = artifact["model"]
    label_encoder = artifact["label_encoder"]
    predicted_label = int(model.predict([text])[0])
    class_labels = np.asarray(model.classes_)
    class_positions = np.flatnonzero(class_labels == predicted_label)
    if class_positions.size == 0:
        raise ValueError("The trained model returned a class absent from its metadata.")

    confidence = float(model.predict_proba([text])[0][int(class_positions[0])])
    category = str(label_encoder.inverse_transform([predicted_label])[0])
    return {
        "predicted_category": category,
        "confidence": round(confidence, 4),
    }


def predict_achievement_probabilities(text: str) -> list[dict[str, str | float]]:
    """Return sorted per-category probabilities for the input achievement text."""
    if not isinstance(text, str) or not normalize_text(text):
        raise ValueError("Achievement text must be a non-empty string.")

    artifact = _load_model_artifact(str(MODEL_PATH.resolve()))
    model = artifact["model"]
    label_encoder = artifact["label_encoder"]
    probabilities = model.predict_proba([text])[0]
    class_labels = np.asarray(model.classes_)
    categories = label_encoder.inverse_transform(class_labels)

    ranked = [
        {
            "category": str(category),
            "probability": round(float(probability), 4),
        }
        for category, probability in zip(categories, probabilities)
    ]
    ranked.sort(key=lambda item: float(item["probability"]), reverse=True)
    return ranked
