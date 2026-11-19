"""Explain text-classifier decisions with SHAP or TF-IDF contributions."""

import importlib.util
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.predict import MODEL_PATH, _load_model_artifact
from src.ml.preprocessing import normalize_text


def explain_achievement(
    text: str,
    *,
    top_k: int = 10,
    model_path: str | Path = MODEL_PATH,
) -> dict[str, Any]:
    """Return predicted class and top word-level contributions for the input."""
    if not isinstance(text, str) or not normalize_text(text):
        raise ValueError("Achievement text must be a non-empty string.")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    artifact = _load_model_artifact(str(Path(model_path).resolve()))
    model = artifact["model"]
    if "tfidf" not in model.named_steps or "classifier" not in model.named_steps:
        raise ValueError("Feature-level TF-IDF explanations are unavailable for this model.")

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    feature_estimator = classifier
    if not hasattr(feature_estimator, "coef_"):
        calibrated_models = getattr(classifier, "calibrated_classifiers_", [])
        if calibrated_models and hasattr(calibrated_models[0].estimator, "coef_"):
            feature_estimator = calibrated_models[0].estimator
        else:
            raise ValueError(
                "The selected classifier does not expose linear feature weights."
            )
    vector = vectorizer.transform([text])
    predicted_label = int(model.predict([text])[0])
    classes = np.asarray(classifier.classes_)
    class_positions = np.flatnonzero(classes == predicted_label)
    if class_positions.size == 0:
        raise ValueError("The trained model returned a class absent from its metadata.")
    class_position = int(class_positions[0])

    feature_names = vectorizer.get_feature_names_out()
    explanation_method = "tfidf_linear_weights"
    contributions: np.ndarray

    if importlib.util.find_spec("shap") is not None:
        import shap

        explainer = shap.LinearExplainer(
            feature_estimator,
            np.zeros((1, len(feature_names))),
        )
        shap_values = explainer.shap_values(vector.toarray())
        if isinstance(shap_values, list):
            contributions = np.asarray(shap_values[class_position])[0]
        else:
            values = np.asarray(shap_values)
            contributions = (
                values[0, :, class_position] if values.ndim == 3 else values[0]
            )
        explanation_method = "shap_linear"
    else:
        weights = np.asarray(feature_estimator.coef_)
        if weights.shape[0] == len(classes):
            class_weights = weights[class_position]
        elif weights.shape[0] == 1 and len(classes) == 2:
            class_weights = weights[0] if class_position == 1 else -weights[0]
        elif weights.shape[0] == len(classes) * (len(classes) - 1) // 2:
            class_weights = np.zeros(weights.shape[1], dtype=float)
            for pair_position, (first, second) in enumerate(
                combinations(range(len(classes)), 2)
            ):
                if class_position == first:
                    class_weights -= weights[pair_position]
                elif class_position == second:
                    class_weights += weights[pair_position]
        else:
            raise ValueError(
                "The selected classifier does not expose class-specific linear features."
            )
        contributions = np.asarray(vector.toarray()[0] * class_weights)

    active_features = np.flatnonzero(vector.toarray()[0])
    ranked_features = sorted(
        (
            {
                "feature": str(feature_names[index]),
                "contribution": float(contributions[index]),
            }
            for index in active_features
        ),
        key=lambda feature: abs(feature["contribution"]),
        reverse=True,
    )[:top_k]
    category = str(artifact["label_encoder"].inverse_transform([predicted_label])[0])
    return {
        "predicted_category": category,
        "method": explanation_method,
        "features": ranked_features,
    }
