"""Request and response models for the achievement API."""

from typing import Literal

from pydantic import BaseModel, Field

from src.database.models import SourceType


class PredictionResponse(BaseModel):
    """Prediction format shared with the ML module."""

    predicted_category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class AchievementResponse(BaseModel):
    """Persisted achievement and its processing metadata."""

    id: int
    student_id: str
    raw_text: str
    source_type: SourceType
    source_filename: str | None
    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    title: str | None
    event_name: str | None
    organization: str | None
    achievement_date: str | None
    award_or_rank: str | None
    is_duplicate: bool
    duplicate_of_id: int | None
    verification_status: Literal["unverified"]
    created_at: str


class StudentAchievementsResponse(BaseModel):
    """One student's achievements and data-derived summary counts."""

    student_id: str
    total_achievements: int
    category_distribution: dict[str, int]
    duplicate_count: int
    achievements: list[AchievementResponse]


class AchievementListResponse(BaseModel):
    """All achievements or the subset matching a category filter."""

    total_achievements: int
    achievements: list[AchievementResponse]


class AnalyticsSummaryResponse(BaseModel):
    """Global analytics counts computed from stored records."""

    total_achievements: int
    category_distribution: dict[str, int]
    unique_students: int
    duplicate_count: int
