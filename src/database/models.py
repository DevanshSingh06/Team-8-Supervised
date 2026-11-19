"""Database record models used by the backend."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StudentRecord:
    """Student identifier stored for achievement ownership."""

    student_id: str
    created_at: str


@dataclass(frozen=True)
class AchievementRecord:
    """Achievement fields persisted by the SQLite CRUD layer."""

    id: int
    student_id: str
    text: str
    predicted_category: str | None
    confidence: float | None
    created_at: str
