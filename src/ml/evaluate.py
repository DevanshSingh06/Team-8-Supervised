"""Evaluation metrics and human-readable test-set reporting."""

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


def evaluate_predictions(
    model_name: str,
    y_true: Sequence[int],
    y_predicted: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute real held-out metrics and print the detailed report."""
    labels = list(range(len(class_names)))
    per_class_report = classification_report(
        y_true,
        y_predicted,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_predicted, labels=labels)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "weighted_precision": float(
            precision_score(y_true, y_predicted, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, y_predicted, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_predicted, average="weighted", zero_division=0)
        ),
        "classification_report": per_class_report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": list(class_names),
    }

    print(f"\n--- {model_name} (held-out test set) ---")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Weighted precision:{metrics['weighted_precision']: .4f}")
    print(f"Weighted recall:   {metrics['weighted_recall']: .4f}")
    print(f"Weighted F1-score: {metrics['weighted_f1']: .4f}")
    print(
        classification_report(
            y_true,
            y_predicted,
            labels=labels,
            target_names=list(class_names),
            digits=4,
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print("Class order:", ", ".join(class_names))
    return metrics
