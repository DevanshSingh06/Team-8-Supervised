"""Request and response models for the achievement API."""

from typing import Literal

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Prediction format shared with the ML module."""

    predicted_category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class AchievementResponse(BaseModel):
    """Stored achievement and optional model prediction."""

    id: int
    student_id: str
    text: str
    prediction: PredictionResponse | None
    prediction_status: Literal["available", "unavailable"]
    created_at: str
