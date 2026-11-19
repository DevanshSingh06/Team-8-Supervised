"""Achievement submission API routes."""

from pathlib import Path
from typing import Callable

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError

from src.backend.schemas import AchievementResponse, PredictionResponse
from src.database.crud import create_achievement
from src.ocr.document_reader import InvalidDocumentError, read_pdf
from src.ocr.image_reader import OCRUnavailableError, read_image

router = APIRouter()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_FILE_TYPES = {
    ".pdf": ("application/pdf",),
    ".png": ("image/png",),
    ".jpg": ("image/jpeg", "image/jpg"),
    ".jpeg": ("image/jpeg", "image/jpg"),
}
SIGNATURES = {
    ".pdf": lambda content: content.startswith(b"%PDF-"),
    ".png": lambda content: content.startswith(b"\x89PNG\r\n\x1a\n"),
    ".jpg": lambda content: content.startswith(b"\xff\xd8\xff"),
    ".jpeg": lambda content: content.startswith(b"\xff\xd8\xff"),
}
Predictor = Callable[[str], dict[str, str | float]]


async def _read_and_validate_upload(upload: UploadFile) -> tuple[str, bytes]:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_FILE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only PDF, PNG, and JPG/JPEG uploads are supported.",
        )

    content_type = (upload.content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if (
        content_type
        and content_type != "application/octet-stream"
        and content_type not in ALLOWED_FILE_TYPES[suffix]
    ):
        raise HTTPException(status_code=415, detail="File extension and media type disagree.")

    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds the 10 MB limit.")
    if not SIGNATURES[suffix](content):
        raise HTTPException(status_code=415, detail="File content does not match its extension.")
    return suffix, content


@router.post(
    "/students/{student_id}/achievements",
    response_model=AchievementResponse,
    status_code=201,
)
async def submit_achievement(
    request: Request,
    student_id: str,
    text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
) -> AchievementResponse:
    """Submit text or a PDF/image document and store its extracted text.

    Send multipart form data containing exactly one of `text` or `file`.
    When configured, the injected predictor receives cleaned text and must
    return `predicted_category` and `confidence`.
    """
    if not student_id.strip() or len(student_id) > 128:
        raise HTTPException(status_code=422, detail="student_id must be 1-128 characters.")
    if (text is None) == (file is None):
        raise HTTPException(
            status_code=422,
            detail="Provide exactly one of text or file.",
        )

    if file is not None:
        suffix, content = await _read_and_validate_upload(file)
        try:
            extracted_text = read_pdf(content) if suffix == ".pdf" else read_image(content)
        except OCRUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except InvalidDocumentError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    else:
        extracted_text = text or ""

    cleaned_text = "\n".join(
        line.strip() for line in extracted_text.splitlines() if line.strip()
    )
    if not cleaned_text:
        raise HTTPException(status_code=422, detail="No readable achievement text was provided.")

    predictor: Predictor | None = request.app.state.predictor
    prediction: PredictionResponse | None = None
    if predictor is not None:
        prediction_data = predictor(cleaned_text)
        try:
            prediction = PredictionResponse(**prediction_data)
        except ValidationError as error:
            raise HTTPException(
                status_code=500,
                detail="The configured predictor returned an invalid result.",
            ) from error

    record = create_achievement(
        request.app.state.database_path,
        student_id=student_id.strip(),
        text=cleaned_text,
        prediction=prediction,
    )
    return AchievementResponse(
        id=record.id,
        student_id=record.student_id,
        text=record.text,
        prediction=prediction,
        prediction_status="available" if prediction is not None else "unavailable",
        created_at=record.created_at,
    )
