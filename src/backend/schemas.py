"""Request and response models for the achievement API."""

from typing import Literal

from pydantic import BaseModel, Field

from src.database.models import SourceType


class PredictionResponse(BaseModel):
    """Prediction format shared with the ML module."""

    predicted_category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class CategoryProbabilityResponse(BaseModel):
    """Per-category probability predicted by the ML classifier."""

    category: str
    probability: float = Field(ge=0.0, le=1.0)


class FeatureContributionResponse(BaseModel):
    """Word or n-gram contribution from the explainability module."""

    feature: str
    contribution: float


class SimilarAchievementResponse(BaseModel):
    """Existing achievement ranked by TF-IDF cosine similarity."""

    achievement_id: int
    student_id: str
    student_name: str | None = None
    title: str | None = None
    predicted_category: str | None = None
    similarity: float = Field(ge=0.0, le=1.0)


class TokenHighlightResponse(BaseModel):
    """Token in raw text annotated with its local XAI attribution weight."""

    token: str
    weight: float


class ContrastiveExplanationResponse(BaseModel):
    """Contrastive XAI comparison between top predicted and runner-up categories."""

    runner_up_category: str
    runner_up_probability: float = Field(ge=0.0, le=1.0)
    favoring_predicted: list[FeatureContributionResponse] = Field(default_factory=list)
    favoring_runner_up: list[FeatureContributionResponse] = Field(default_factory=list)


class CounterfactualProofResponse(BaseModel):
    """Faithfulness test measuring probability drop when top XAI words are masked."""

    masked_words: list[str] = Field(default_factory=list)
    masked_text: str
    original_probability: float = Field(ge=0.0, le=1.0)
    perturbed_probability: float = Field(ge=0.0, le=1.0)
    probability_drop: float
    perturbed_category: str
    perturbed_confidence: float = Field(ge=0.0, le=1.0)


class DecisionMathResponse(BaseModel):
    """Linear decision breakdown (intercept + feature contributions = logit)."""

    intercept: float
    feature_sum: float
    decision_score: float


class AIAnalysisRequest(BaseModel):
    """Text payload for interactive AI classification and explainability."""

    text: str = Field(min_length=1)


class AIAnalysisResponse(BaseModel):
    """Full AI breakdown: category probabilities, XAI keywords, metadata, and similarity."""

    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    explanation_method: str
    category_probabilities: list[CategoryProbabilityResponse]
    features: list[FeatureContributionResponse]
    supporting_features: list[FeatureContributionResponse] = Field(default_factory=list)
    opposing_features: list[FeatureContributionResponse] = Field(default_factory=list)
    token_highlights: list[TokenHighlightResponse] = Field(default_factory=list)
    decision_math: DecisionMathResponse | None = None
    contrastive: ContrastiveExplanationResponse | None = None
    counterfactual: CounterfactualProofResponse | None = None
    extracted_information: dict[str, str | None]
    similar_achievements: list[SimilarAchievementResponse]


class AIModelInfoResponse(BaseModel):
    """Trained model metadata and held-out benchmark evaluation."""

    selected_model: str
    selection_metric: str
    dataset_rows: int
    dataset_note: str
    trained_at_utc: str
    models: dict[str, dict[str, object]]


class AchievementResponse(BaseModel):
    """Persisted achievement and its processing metadata."""

    id: int
    student_id: str
    student_name: str | None = None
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
    category_probabilities: list[CategoryProbabilityResponse] = Field(default_factory=list)
    ai_explanation: list[FeatureContributionResponse] = Field(default_factory=list)
    token_highlights: list[TokenHighlightResponse] = Field(default_factory=list)


class StudentSummaryResponse(BaseModel):
    """Registered student summary for dropdowns and directory views."""

    student_id: str
    student_name: str | None = None
    achievement_count: int
    created_at: str


class StudentListResponse(BaseModel):
    """List of registered students."""

    total_students: int
    students: list[StudentSummaryResponse]


class StudentAchievementsResponse(BaseModel):
    """One student's achievements and data-derived summary counts."""

    student_id: str
    student_name: str | None = None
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
