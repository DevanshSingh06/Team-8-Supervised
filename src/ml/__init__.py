"""Supervised machine-learning components."""

from src.ml.predict import predict_achievement
from src.ml.preprocessing import normalize_text

__all__ = ["normalize_text", "predict_achievement"]
