"""Achievement submission, retrieval, and analytics API routes."""

import json
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Path as PathParameter
from fastapi import Query, Request, UploadFile
from pydantic import ValidationError

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from src.backend.schemas import (
    AIAnalysisRequest,
    AIAnalysisResponse,
    AIModelInfoResponse,
    AchievementListResponse,
    AchievementResponse,
    AnalyticsSummaryResponse,
    CategoryProbabilityResponse,
    ContrastiveExplanationResponse,
    CounterfactualProofResponse,
    DecisionMathResponse,
    FeatureContributionResponse,
    PredictionResponse,
    SimilarAchievementResponse,
    StudentAchievementsResponse,
    StudentListResponse,
    StudentSummaryResponse,
    TokenHighlightResponse,
)
from src.database.crud import (
    create_achievement,
    get_analytics_summary,
    get_student_summary,
    list_achievements_for_student,
    list_all_achievements,
    list_students,
)
from src.database.models import AchievementRecord, SourceType
from src.duplicate.duplicate_detector import (
    find_duplicate,
    find_similar_achievements,
)
from src.extraction.information_extractor import extract_information
from src.ml.explainability import (
    explain_achievement,
    explain_achievement_detailed,
)
from src.ml.predict import predict_achievement, predict_achievement_probabilities
from src.ml.preprocessing import normalize_text
from src.ocr.document_reader import InvalidDocumentError, read_pdf
from src.ocr.image_reader import OCRUnavailableError, read_image

router = APIRouter()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_FILE_TYPES: dict[str, tuple[SourceType, tuple[str, ...]]] = {
    ".pdf": ("pdf", ("application/pdf",)),
    ".png": ("image", ("image/png",)),
    ".jpg": ("image", ("image/jpeg", "image/jpg")),
    ".jpeg": ("image", ("image/jpeg", "image/jpg")),
}
SIGNATURES = {
    ".pdf": lambda content: content.startswith(b"%PDF-"),
    ".png": lambda content: content.startswith(b"\x89PNG\r\n\x1a\n"),
    ".jpg": lambda content: content.startswith(b"\xff\xd8\xff"),
    ".jpeg": lambda content: content.startswith(b"\xff\xd8\xff"),
}


async def _read_and_validate_upload(
    upload: UploadFile,
) -> tuple[SourceType, str, bytes]:
    filename = Path(upload.filename or "").name
    suffix = Path(filename).suffix.lower()
    file_type = ALLOWED_FILE_TYPES.get(suffix)
    if file_type is None:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, PNG, and JPG/JPEG uploads are supported.",
        )

    source_type, allowed_media_types = file_type
    content_type = (upload.content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if (
        content_type
        and content_type != "application/octet-stream"
        and content_type not in allowed_media_types
    ):
        raise HTTPException(status_code=400, detail="File extension and media type disagree.")

    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds the 10 MB limit.")
    if not SIGNATURES[suffix](content):
        raise HTTPException(status_code=400, detail="File content does not match its extension.")
    return source_type, filename, content


def _clean_submission_text(text: str) -> str:
    """Trim document lines while retaining original case and punctuation."""
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _achievement_response(
    record: AchievementRecord,
    *,
    category_probabilities: list[CategoryProbabilityResponse] | None = None,
    ai_explanation: list[FeatureContributionResponse] | None = None,
    token_highlights: list[TokenHighlightResponse] | None = None,
) -> AchievementResponse:
    return AchievementResponse(
        id=record.id,
        student_id=record.student_id,
        student_name=record.student_name,
        raw_text=record.raw_text,
        source_type=record.source_type,
        source_filename=record.source_filename,
        predicted_category=record.predicted_category,
        confidence=record.confidence,
        title=record.title,
        event_name=record.event_name,
        organization=record.organization,
        achievement_date=record.achievement_date,
        award_or_rank=record.award_or_rank,
        is_duplicate=record.is_duplicate,
        duplicate_of_id=record.duplicate_of_id,
        verification_status=record.verification_status,
        created_at=record.created_at,
        category_probabilities=category_probabilities or [],
        ai_explanation=ai_explanation or [],
        token_highlights=token_highlights or [],
    )


@router.post(
    "/students/{student_id}/achievements",
    response_model=AchievementResponse,
    status_code=201,
)
async def submit_achievement(
    request: Request,
    student_id: str = PathParameter(min_length=1, max_length=128),
    student_name: str | None = Form(default=None),
    text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
) -> AchievementResponse:
    """Create an achievement from form text, a document, or both."""
    student_id = student_id.strip()
    if not student_id:
        raise HTTPException(status_code=400, detail="student_id must not be blank.")
    text_part = _clean_submission_text(text or "")
    source_type: SourceType = "text"
    source_filename: str | None = None
    document_text = ""

    if file is not None:
        source_type, source_filename, content = await _read_and_validate_upload(file)
        try:
            document_text = read_pdf(content) if source_type == "pdf" else read_image(content)
        except OCRUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except InvalidDocumentError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        document_text = _clean_submission_text(document_text)

    raw_text = "\n\n".join(part for part in (text_part, document_text) if part)
    if not raw_text:
        raise HTTPException(
            status_code=400,
            detail="Provide non-empty text or a supported file containing readable text.",
        )
    if not normalize_text(raw_text):
        raise HTTPException(status_code=400, detail="Achievement text contains no readable words.")

    try:
        prediction = PredictionResponse(**predict_achievement(raw_text))
        probabilities = [
            CategoryProbabilityResponse(**item)
            for item in predict_achievement_probabilities(raw_text)
        ]
        explanation_data = explain_achievement_detailed(raw_text, top_k=8)
        ai_explanation = [
            FeatureContributionResponse(**feature)
            for feature in explanation_data["features"]
        ]
        token_highlights = [
            TokenHighlightResponse(**item)
            for item in explanation_data["token_highlights"]
        ]
    except ValidationError as error:
        raise HTTPException(status_code=500, detail="The ML predictor returned an invalid result.") from error

    information = extract_information(raw_text)
    existing = list_achievements_for_student(
        request.app.state.database_path,
        student_id,
    )
    duplicate = find_duplicate(raw_text, existing)
    record = create_achievement(
        request.app.state.database_path,
        student_id=student_id,
        student_name=student_name,
        raw_text=raw_text,
        source_type=source_type,
        source_filename=source_filename,
        predicted_category=prediction.predicted_category,
        confidence=prediction.confidence,
        title=information["title"],
        event_name=information["event_name"],
        organization=information["organization"],
        achievement_date=information["achievement_date"],
        award_or_rank=information["award_or_rank"],
        is_duplicate=duplicate is not None,
        duplicate_of_id=duplicate.achievement_id if duplicate else None,
    )
    return _achievement_response(
        record,
        category_probabilities=probabilities,
        ai_explanation=ai_explanation,
        token_highlights=token_highlights,
    )


@router.get("/students", response_model=StudentListResponse)
def get_students(request: Request) -> StudentListResponse:
    """List registered students for searchable lookup."""
    students = list_students(request.app.state.database_path)
    return StudentListResponse(
        total_students=len(students),
        students=[
            StudentSummaryResponse(
                student_id=student.student_id,
                student_name=student.student_name,
                achievement_count=student.achievement_count,
                created_at=student.created_at,
            )
            for student in students
        ],
    )


@router.get(
    "/students/{student_id}/achievements",
    response_model=StudentAchievementsResponse,
)
def get_student_achievements(
    request: Request,
    student_id: str = PathParameter(min_length=1, max_length=128),
) -> StudentAchievementsResponse:
    """List a student's records and summary counts from SQLite."""
    student_id = student_id.strip()
    if not student_id:
        raise HTTPException(status_code=400, detail="student_id must not be blank.")
    records = list_achievements_for_student(request.app.state.database_path, student_id)
    summary = get_student_summary(request.app.state.database_path, student_id)
    return StudentAchievementsResponse(
        student_id=student_id,
        achievements=[_achievement_response(record) for record in records],
        **summary,
    )


@router.get("/achievements", response_model=AchievementListResponse)
def get_achievements(
    request: Request,
    category: str | None = Query(default=None),
) -> AchievementListResponse:
    """List stored achievements, optionally filtered by predicted category."""
    if category is not None and category not in SUPPORTED_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported category. Choose one of: {', '.join(SUPPORTED_CATEGORIES)}.",
        )
    records = list_all_achievements(request.app.state.database_path, category)
    return AchievementListResponse(
        total_achievements=len(records),
        achievements=[_achievement_response(record) for record in records],
    )


@router.get("/analytics/summary", response_model=AnalyticsSummaryResponse)
def get_analytics(request: Request) -> AnalyticsSummaryResponse:
    """Return global counts computed from persisted achievements."""
    return AnalyticsSummaryResponse(
        **get_analytics_summary(request.app.state.database_path)
    )


@router.post("/ai/analyze", response_model=AIAnalysisResponse)
def analyze_achievement_with_ai(
    request: Request,
    payload: AIAnalysisRequest,
) -> AIAnalysisResponse:
    """Run live ML classification, XAI keyword attribution, NER/regex extraction, and similarity search."""
    cleaned_text = _clean_submission_text(payload.text)
    if not cleaned_text or not normalize_text(cleaned_text):
        raise HTTPException(
            status_code=400,
            detail="Provide achievement text containing readable words.",
        )

    prediction = PredictionResponse(**predict_achievement(cleaned_text))
    probabilities = [
        CategoryProbabilityResponse(**item)
        for item in predict_achievement_probabilities(cleaned_text)
    ]
    explanation = explain_achievement_detailed(cleaned_text, top_k=10)
    extracted = extract_information(cleaned_text)
    existing_records = list_all_achievements(request.app.state.database_path)
    similar_matches = [
        SimilarAchievementResponse(
            achievement_id=record.id,
            student_id=record.student_id,
            student_name=record.student_name,
            title=record.title,
            predicted_category=record.predicted_category,
            similarity=score,
        )
        for record, score in find_similar_achievements(cleaned_text, existing_records, top_k=5)
    ]

    contrastive_data = explanation["contrastive"]
    counterfactual_data = explanation["counterfactual"]
    return AIAnalysisResponse(
        predicted_category=prediction.predicted_category,
        confidence=prediction.confidence,
        explanation_method=str(explanation["method"]),
        category_probabilities=probabilities,
        features=[
            FeatureContributionResponse(**feature)
            for feature in explanation["features"]
        ],
        supporting_features=[
            FeatureContributionResponse(**feature)
            for feature in explanation["supporting_features"]
        ],
        opposing_features=[
            FeatureContributionResponse(**feature)
            for feature in explanation["opposing_features"]
        ],
        token_highlights=[
            TokenHighlightResponse(**item)
            for item in explanation["token_highlights"]
        ],
        decision_math=DecisionMathResponse(**explanation["decision_math"]),
        contrastive=ContrastiveExplanationResponse(
            runner_up_category=str(contrastive_data["runner_up_category"]),
            runner_up_probability=float(contrastive_data["runner_up_probability"]),
            favoring_predicted=[
                FeatureContributionResponse(**item)
                for item in contrastive_data["favoring_predicted"]
            ],
            favoring_runner_up=[
                FeatureContributionResponse(**item)
                for item in contrastive_data["favoring_runner_up"]
            ],
        ),
        counterfactual=CounterfactualProofResponse(**counterfactual_data),
        extracted_information=dict(extracted),
        similar_achievements=similar_matches,
    )


@router.get("/ai/model-info", response_model=AIModelInfoResponse)
def get_ai_model_info() -> AIModelInfoResponse:
    """Return trained model comparison and evaluation metrics."""
    report_path = Path(__file__).resolve().parents[2] / "models" / "evaluation_report.json"
    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="Evaluation report not found.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return AIModelInfoResponse(
        selected_model=str(report["selected_model"]),
        selection_metric=str(report["selection_metric"]),
        dataset_rows=int(report["dataset_rows"]),
        dataset_note=str(report.get("dataset_note", "")),
        trained_at_utc=str(report.get("trained_at_utc", "")),
        models=dict(report["models"]),
    )
