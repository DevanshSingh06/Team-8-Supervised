"""Achievement submission, retrieval, and analytics API routes."""

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Path as PathParameter
from fastapi import Query, Request, UploadFile
from pydantic import ValidationError

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from src.backend.schemas import (
    AchievementListResponse,
    AchievementResponse,
    AnalyticsSummaryResponse,
    PredictionResponse,
    StudentAchievementsResponse,
)
from src.database.crud import (
    create_achievement,
    get_analytics_summary,
    get_student_summary,
    list_achievements_for_student,
    list_all_achievements,
)
from src.database.models import AchievementRecord, SourceType
from src.duplicate.duplicate_detector import find_duplicate
from src.extraction.information_extractor import extract_information
from src.ml.predict import predict_achievement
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


def _achievement_response(record: AchievementRecord) -> AchievementResponse:
    return AchievementResponse(
        id=record.id,
        student_id=record.student_id,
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
    )


@router.post(
    "/students/{student_id}/achievements",
    response_model=AchievementResponse,
    status_code=201,
)
async def submit_achievement(
    request: Request,
    student_id: str = PathParameter(min_length=1, max_length=128),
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
    return _achievement_response(record)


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
