"""Database record models used by the backend."""

from dataclasses import dataclass
from typing import Literal


SourceType = Literal["text", "pdf", "image"]


@dataclass(frozen=True)
class StudentRecord:
    """Persisted student entry and achievement count."""

    student_id: str
    student_name: str | None
    achievement_count: int
    created_at: str


@dataclass(frozen=True)
class AchievementRecord:
    """Persisted student achievement and its processing results."""

    id: int
    student_id: str
    raw_text: str
    source_type: SourceType
    source_filename: str | None
    predicted_category: str | None
    confidence: float | None
    title: str | None
    event_name: str | None
    organization: str | None
    achievement_date: str | None
    award_or_rank: str | None
    is_duplicate: bool
    duplicate_of_id: int | None
    verification_status: str
    created_at: str
    student_name: str | None = None
