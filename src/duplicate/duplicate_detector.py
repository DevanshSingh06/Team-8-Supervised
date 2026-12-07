"""TF-IDF cosine-similarity detection of possible duplicate submissions."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.database.models import AchievementRecord
from src.ml.preprocessing import normalize_text

DUPLICATE_SIMILARITY_THRESHOLD = 0.85


@dataclass(frozen=True)
class DuplicateMatch:
    """Existing achievement that exceeds the duplicate similarity threshold."""

    achievement_id: int
    similarity: float


def find_duplicate(
    text: str,
    existing_achievements: Sequence[AchievementRecord],
    *,
    threshold: float = DUPLICATE_SIMILARITY_THRESHOLD,
) -> DuplicateMatch | None:
    """Return the closest matching record when similarity reaches the threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Duplicate similarity threshold must be between 0 and 1.")
    if not isinstance(text, str):
        raise ValueError("Achievement text must be a string.")

    normalized_text = normalize_text(text)
    if not any(len(token) > 1 for token in normalized_text.split()):
        return None

    candidates: list[tuple[int, str]] = []
    for record in existing_achievements:
        candidate_text = normalize_text(record.raw_text)
        if any(len(token) > 1 for token in candidate_text.split()):
            candidates.append((record.id, candidate_text))
    if not candidates:
        return None

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(
        [normalized_text, *(candidate_text for _, candidate_text in candidates)]
    )
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    best_position = int(np.argmax(similarities))
    best_similarity = float(similarities[best_position])
    if best_similarity < threshold:
        return None
    return DuplicateMatch(
        achievement_id=candidates[best_position][0],
        similarity=best_similarity,
    )


def find_similar_achievements(
    text: str,
    existing_achievements: Sequence[AchievementRecord],
    *,
    top_k: int = 5,
) -> list[tuple[AchievementRecord, float]]:
    """Return the top-k most similar existing records using TF-IDF cosine similarity."""
    if not isinstance(text, str):
        raise ValueError("Achievement text must be a string.")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    normalized_text = normalize_text(text)
    if not any(len(token) > 1 for token in normalized_text.split()):
        return []

    candidates: list[tuple[AchievementRecord, str]] = []
    for record in existing_achievements:
        candidate_text = normalize_text(record.raw_text)
        if any(len(token) > 1 for token in candidate_text.split()):
            candidates.append((record, candidate_text))
    if not candidates:
        return []

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(
        [normalized_text, *(candidate_text for _, candidate_text in candidates)]
    )
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    ranked_indices = np.argsort(similarities)[::-1][:top_k]
    return [
        (candidates[int(idx)][0], round(float(similarities[int(idx)]), 4))
        for idx in ranked_indices
        if float(similarities[int(idx)]) > 0.0
    ]
