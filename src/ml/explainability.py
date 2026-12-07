"""Explain text-classifier decisions with SHAP, linear weights, contrastive & counterfactual XAI."""

import importlib.util
from itertools import combinations
from pathlib import Path
import re
from typing import Any

import numpy as np

from src.ml.predict import MODEL_PATH, _load_model_artifact
from src.ml.preprocessing import normalize_text


def _extract_class_weights(
    feature_estimator: Any,
    classes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-class linear weight vectors and intercepts of shape (K, V) and (K,)."""
    weights = np.asarray(feature_estimator.coef_, dtype=float)
    intercepts = np.asarray(
        getattr(feature_estimator, "intercept_", np.zeros(len(classes))),
        dtype=float,
    )
    num_classes = len(classes)
    num_features = weights.shape[1]

    if weights.shape[0] == num_classes:
        return weights, intercepts[:num_classes]

    if weights.shape[0] == 1 and num_classes == 2:
        w_matrix = np.vstack([-weights[0], weights[0]])
        b_vec = np.array([-intercepts[0], intercepts[0]], dtype=float)
        return w_matrix, b_vec

    if weights.shape[0] == num_classes * (num_classes - 1) // 2:
        w_matrix = np.zeros((num_classes, num_features), dtype=float)
        b_vec = np.zeros(num_classes, dtype=float)
        for pair_position, (first, second) in enumerate(combinations(range(num_classes), 2)):
            w_matrix[first] -= weights[pair_position]
            w_matrix[second] += weights[pair_position]
            if pair_position < len(intercepts):
                b_vec[first] -= intercepts[pair_position]
                b_vec[second] += intercepts[pair_position]
        return w_matrix, b_vec

    raise ValueError("The selected classifier does not expose class-specific linear features.")


def _resolve_linear_estimator(classifier: Any) -> Any:
    if hasattr(classifier, "coef_"):
        return classifier
    calibrated_models = getattr(classifier, "calibrated_classifiers_", [])
    if calibrated_models and hasattr(calibrated_models[0].estimator, "coef_"):
        return calibrated_models[0].estimator
    raise ValueError("The selected classifier does not expose linear feature weights.")


def _compute_contributions(
    vector: Any,
    feature_estimator: Any,
    feature_names: np.ndarray,
    class_position: int,
    w_matrix: np.ndarray,
) -> tuple[np.ndarray, str]:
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
        return contributions, "shap_linear"

    contributions = np.asarray(vector.toarray()[0] * w_matrix[class_position], dtype=float)
    return contributions, "tfidf_linear_weights"


def _token_attributions_for_text(
    text: str,
    feature_weights: dict[str, float],
) -> list[dict[str, Any]]:
    """Map n-gram weights back to raw text segments for inline XAI highlighting."""
    segments = re.findall(r"\S+|\s+", text)
    word_indices: list[int] = []
    word_norms: list[str] = []
    for idx, seg in enumerate(segments):
        if seg.isspace():
            continue
        norm = normalize_text(seg)
        if norm:
            word_indices.append(idx)
            word_norms.append(norm)

    word_scores = [0.0] * len(word_norms)
    for pos, norm_word in enumerate(word_norms):
        # Single-word token contribution
        if norm_word in feature_weights:
            word_scores[pos] += feature_weights[norm_word]
        # Share bigram contributions evenly across participating adjacent words
        if pos + 1 < len(word_norms):
            bigram = f"{norm_word} {word_norms[pos + 1]}"
            if bigram in feature_weights:
                half = feature_weights[bigram] * 0.5
                word_scores[pos] += half
                word_scores[pos + 1] += half

    pos_to_score = {
        word_indices[pos]: word_scores[pos]
        for pos in range(len(word_indices))
    }
    return [
        {
            "token": seg,
            "weight": round(float(pos_to_score.get(idx, 0.0)), 4),
        }
        for idx, seg in enumerate(segments)
    ]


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
    feature_estimator = _resolve_linear_estimator(classifier)

    vector = vectorizer.transform([text])
    predicted_label = int(model.predict([text])[0])
    classes = np.asarray(classifier.classes_)
    class_positions = np.flatnonzero(classes == predicted_label)
    if class_positions.size == 0:
        raise ValueError("The trained model returned a class absent from its metadata.")
    class_position = int(class_positions[0])

    feature_names = vectorizer.get_feature_names_out()
    w_matrix, _ = _extract_class_weights(feature_estimator, classes)
    contributions, explanation_method = _compute_contributions(
        vector,
        feature_estimator,
        feature_names,
        class_position,
        w_matrix,
    )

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


def explain_achievement_detailed(
    text: str,
    *,
    top_k: int = 8,
    model_path: str | Path = MODEL_PATH,
) -> dict[str, Any]:
    """Return rich XAI: supporting/opposing words, inline highlights, contrastive & counterfactual proof."""
    if not isinstance(text, str) or not normalize_text(text):
        raise ValueError("Achievement text must be a non-empty string.")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    artifact = _load_model_artifact(str(Path(model_path).resolve()))
    model = artifact["model"]
    label_encoder = artifact["label_encoder"]
    if "tfidf" not in model.named_steps or "classifier" not in model.named_steps:
        raise ValueError("Feature-level TF-IDF explanations are unavailable for this model.")

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    feature_estimator = _resolve_linear_estimator(classifier)

    vector = vectorizer.transform([text])
    probs = model.predict_proba([text])[0]
    classes = np.asarray(classifier.classes_)
    sorted_positions = np.argsort(probs)[::-1]
    pred_pos = int(sorted_positions[0])
    runner_pos = int(sorted_positions[1]) if len(sorted_positions) > 1 else pred_pos

    pred_category = str(label_encoder.inverse_transform([int(classes[pred_pos])])[0])
    runner_category = str(label_encoder.inverse_transform([int(classes[runner_pos])])[0])
    pred_prob = float(probs[pred_pos])
    runner_prob = float(probs[runner_pos])

    feature_names = vectorizer.get_feature_names_out()
    w_matrix, b_vec = _extract_class_weights(feature_estimator, classes)
    contributions, explanation_method = _compute_contributions(
        vector,
        feature_estimator,
        feature_names,
        pred_pos,
        w_matrix,
    )

    vec_dense = vector.toarray()[0]
    active_indices = np.flatnonzero(vec_dense)
    all_active = [
        {
            "feature": str(feature_names[idx]),
            "contribution": float(contributions[idx]),
        }
        for idx in active_indices
    ]
    supporting = sorted(
        (item for item in all_active if item["contribution"] > 0),
        key=lambda item: item["contribution"],
        reverse=True,
    )[:top_k]
    opposing = sorted(
        (item for item in all_active if item["contribution"] < 0),
        key=lambda item: item["contribution"],
    )[:top_k]

    ranked_abs = sorted(
        all_active,
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )[:top_k]

    feature_weight_map = {item["feature"]: item["contribution"] for item in all_active}
    token_highlights = _token_attributions_for_text(text, feature_weight_map)

    # Contrastive XAI: feature weight differences between predicted class and runner-up
    contrast_diffs = vec_dense * (w_matrix[pred_pos] - w_matrix[runner_pos])
    contrast_items = [
        {
            "feature": str(feature_names[idx]),
            "contribution": round(float(contrast_diffs[idx]), 4),
        }
        for idx in active_indices
    ]
    favoring_predicted = sorted(
        (item for item in contrast_items if item["contribution"] > 0),
        key=lambda item: item["contribution"],
        reverse=True,
    )[:5]
    favoring_runner_up = sorted(
        (item for item in contrast_items if item["contribution"] < 0),
        key=lambda item: item["contribution"],
    )[:5]

    # Counterfactual faithfulness proof: mask top supporting words and re-predict
    masked_words: list[str] = []
    for item in supporting:
        for word in item["feature"].split():
            if word not in masked_words and len(word) > 1:
                masked_words.append(word)
            if len(masked_words) >= 3:
                break
        if len(masked_words) >= 3:
            break

    perturbed_text = text
    for word in masked_words:
        perturbed_text = re.sub(
            rf"\b{re.escape(word)}\b",
            "[MASK]",
            perturbed_text,
            flags=re.IGNORECASE,
        )

    if normalize_text(perturbed_text.replace("[MASK]", "")):
        perturbed_probs = model.predict_proba([perturbed_text])[0]
        perturbed_pred_pos = int(np.argmax(perturbed_probs))
        perturbed_orig_class_prob = float(perturbed_probs[pred_pos])
        perturbed_category = str(
            label_encoder.inverse_transform([int(classes[perturbed_pred_pos])])[0]
        )
        perturbed_confidence = float(perturbed_probs[perturbed_pred_pos])
    else:
        perturbed_orig_class_prob = pred_prob
        perturbed_category = pred_category
        perturbed_confidence = pred_prob

    intercept = float(b_vec[pred_pos])
    feature_sum = float(np.sum(contributions[active_indices])) if active_indices.size else 0.0
    decision_score = intercept + feature_sum

    return {
        "predicted_category": pred_category,
        "confidence": round(pred_prob, 4),
        "method": explanation_method,
        "features": ranked_abs,
        "supporting_features": supporting,
        "opposing_features": opposing,
        "token_highlights": token_highlights,
        "decision_math": {
            "intercept": round(intercept, 4),
            "feature_sum": round(feature_sum, 4),
            "decision_score": round(decision_score, 4),
        },
        "contrastive": {
            "runner_up_category": runner_category,
            "runner_up_probability": round(runner_prob, 4),
            "favoring_predicted": favoring_predicted,
            "favoring_runner_up": favoring_runner_up,
        },
        "counterfactual": {
            "masked_words": masked_words,
            "masked_text": perturbed_text,
            "original_probability": round(pred_prob, 4),
            "perturbed_probability": round(perturbed_orig_class_prob, 4),
            "probability_drop": round(pred_prob - perturbed_orig_class_prob, 4),
            "perturbed_category": perturbed_category,
            "perturbed_confidence": round(perturbed_confidence, 4),
        },
    }
