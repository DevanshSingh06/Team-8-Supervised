"""HTTP helpers for the Streamlit frontend and FastAPI backend."""

import json
import os
import uuid
from pathlib import PurePath
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_SECONDS = 10
HEALTH_TIMEOUT_SECONDS = 3
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}


class BackendAPIError(Exception):
    """A readable error returned while communicating with the backend."""

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class UploadFileLike(Protocol):
    """The subset of Streamlit's UploadedFile used to submit documents."""

    name: str
    type: str

    def getvalue(self) -> bytes:
        """Return the uploaded file contents."""


def get_api_base_url(override: str | None = None) -> str:
    """Return the selected backend URL without a trailing slash."""
    if override is not None:
        configured_url = override
    else:
        configured_url = (
            os.environ.get("BACKEND_URL")
            or os.environ.get("ACHIEVEMENT_API_URL")
            or DEFAULT_API_BASE_URL
        )
    return configured_url.strip().rstrip("/") or DEFAULT_API_BASE_URL


def _validated_base_url(base_url: str | None = None) -> str:
    api_url = get_api_base_url(base_url)
    parsed_url = urlsplit(api_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise BackendAPIError("Backend URL must be an absolute HTTP or HTTPS URL.")
    return api_url


def _error_detail(error: HTTPError) -> str:
    try:
        payload = json.loads(error.read().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
        return payload["detail"]
    return f"Backend returned HTTP {error.code}."


def _request_json(
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    method: str = "GET",
) -> dict[str, object]:
    request = Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise BackendAPIError(_error_detail(error), error.code) from error
    except (URLError, TimeoutError, OSError) as error:
        raise BackendAPIError(f"Could not connect to the backend: {error}.") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BackendAPIError("Backend returned an unreadable JSON response.") from error

    if not isinstance(payload, dict):
        raise BackendAPIError("Backend returned an unexpected response.")
    return payload


def check_backend_health(base_url: str | None = None) -> tuple[bool, str]:
    """Check the backend health endpoint and return a user-readable status."""
    try:
        api_url = _validated_base_url(base_url)
    except BackendAPIError as error:
        return False, error.detail

    try:
        with urlopen(
            f"{api_url}/health",
            timeout=HEALTH_TIMEOUT_SECONDS,
        ) as response:
            payload = json.loads(response.read())
    except HTTPError as error:
        return False, f"Backend health check returned HTTP {error.code}."
    except (URLError, TimeoutError, OSError) as error:
        return False, f"Could not connect to the backend at {api_url}: {error}."
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False, "Backend returned an unreadable health response."

    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return False, "Backend health endpoint returned an unexpected response."
    return True, "Connected to the FastAPI backend."


def build_submission_payload(
    text: str | None,
    uploaded_file: UploadFileLike | None,
    student_name: str | None = None,
) -> tuple[bytes, str]:
    """Encode the backend's multipart form fields and optional file."""
    if text is not None and not isinstance(text, str):
        raise ValueError("Achievement description must be text.")
    if student_name is not None and not isinstance(student_name, str):
        raise ValueError("Student name must be text.")
    normalized_text = text.strip() if text else ""
    normalized_name = " ".join(student_name.split()).strip() if student_name else ""

    file_bytes: bytes | None = None
    filename = ""
    content_type = ""
    if uploaded_file is not None:
        filename = PurePath(uploaded_file.name.replace("\\", "/")).name
        suffix = PurePath(filename).suffix.lower()
        if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            raise ValueError("Choose a PDF, PNG, JPG, or JPEG file.")
        file_bytes = uploaded_file.getvalue()
        if not file_bytes:
            raise ValueError("The selected file is empty.")
        content_type = uploaded_file.type or "application/octet-stream"

    if not normalized_text and uploaded_file is None:
        raise ValueError("Enter an achievement description or choose a file.")

    boundary = f"----AchievementPlatform{uuid.uuid4().hex}"
    boundary_bytes = boundary.encode("ascii")
    parts: list[bytes] = []
    if normalized_name:
        parts.extend(
            [
                b"--" + boundary_bytes + b"\r\n",
                b'Content-Disposition: form-data; name="student_name"\r\n\r\n',
                normalized_name.encode("utf-8") + b"\r\n",
            ]
        )
    if normalized_text:
        parts.extend(
            [
                b"--" + boundary_bytes + b"\r\n",
                b'Content-Disposition: form-data; name="text"\r\n\r\n',
                normalized_text.encode("utf-8") + b"\r\n",
            ]
        )
    if uploaded_file is not None and file_bytes is not None:
        safe_filename = (
            filename.replace('"', "_")
            .replace("\r", "_")
            .replace("\n", "_")
        )
        parts.extend(
            [
                b"--" + boundary_bytes + b"\r\n",
                (
                    'Content-Disposition: form-data; name="file"; '
                    f'filename="{safe_filename}"\r\n'
                ).encode("utf-8"),
                f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
                file_bytes + b"\r\n",
            ]
        )
    parts.append(b"--" + boundary_bytes + b"--\r\n")
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def submit_achievement(
    student_id: str,
    text: str | None = None,
    uploaded_file: UploadFileLike | None = None,
    base_url: str | None = None,
    student_name: str | None = None,
) -> dict[str, object]:
    """Submit text and/or a supported document using the agreed API contract."""
    if not isinstance(student_id, str) or not student_id.strip():
        raise ValueError("Enter a student ID.")
    payload, content_type = build_submission_payload(
        text,
        uploaded_file,
        student_name=student_name,
    )
    api_url = _validated_base_url(base_url)
    encoded_student_id = quote(student_id.strip(), safe="")
    result = _request_json(
        f"{api_url}/students/{encoded_student_id}/achievements",
        data=payload,
        headers={"Content-Type": content_type, "Accept": "application/json"},
        method="POST",
    )
    required_keys = {
        "id",
        "student_id",
        "predicted_category",
        "confidence",
        "verification_status",
    }
    if not required_keys.issubset(result):
        raise BackendAPIError("Backend returned an incomplete achievement record.")
    return result


def fetch_achievements(
    base_url: str | None = None,
    category: str | None = None,
) -> dict[str, object]:
    """Fetch all achievements or those matching a predicted category."""
    api_url = _validated_base_url(base_url)
    query = f"?{urlencode({'category': category})}" if category else ""
    result = _request_json(f"{api_url}/achievements{query}")
    records = result.get("achievements")
    total = result.get("total_achievements")
    if (
        not isinstance(records, list)
        or not isinstance(total, int)
        or isinstance(total, bool)
        or total < 0
        or any(not isinstance(record, dict) for record in records)
    ):
        raise BackendAPIError("Backend returned an invalid achievements list.")
    return result


def fetch_analytics_summary(base_url: str | None = None) -> dict[str, object]:
    """Fetch the real, persisted database summary."""
    result = _request_json(f"{_validated_base_url(base_url)}/analytics/summary")
    count_keys = ("total_achievements", "unique_students", "duplicate_count")
    distribution = result.get("category_distribution")
    if (
        any(
            not isinstance(result.get(key), int)
            or isinstance(result.get(key), bool)
            or result[key] < 0
            for key in count_keys
        )
        or not isinstance(distribution, dict)
        or any(
            not isinstance(category, str)
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
            for category, count in distribution.items()
        )
    ):
        raise BackendAPIError("Backend returned an invalid analytics summary.")
    return result


def fetch_student_achievements(
    student_id: str,
    base_url: str | None = None,
) -> dict[str, object]:
    """Fetch a student's stored achievements and database-derived summary."""
    if not isinstance(student_id, str) or not student_id.strip():
        raise ValueError("Enter a student ID.")
    api_url = _validated_base_url(base_url)
    encoded_student_id = quote(student_id.strip(), safe="")
    result = _request_json(
        f"{api_url}/students/{encoded_student_id}/achievements"
    )
    if (
        not isinstance(result.get("achievements"), list)
        or not isinstance(result.get("category_distribution"), dict)
        or not isinstance(result.get("total_achievements"), int)
    ):
        raise BackendAPIError("Backend returned an invalid student profile.")
    return result


def fetch_students(base_url: str | None = None) -> dict[str, object]:
    """Fetch registered students and their names for dropdown lookup."""
    api_url = _validated_base_url(base_url)
    result = _request_json(f"{api_url}/students")
    students = result.get("students")
    total = result.get("total_students")
    if (
        not isinstance(students, list)
        or not isinstance(total, int)
        or isinstance(total, bool)
        or total < 0
        or any(not isinstance(student, dict) for student in students)
    ):
        raise BackendAPIError("Backend returned an invalid student directory.")
    return result


def analyze_achievement_with_ai(
    text: str,
    base_url: str | None = None,
) -> dict[str, object]:
    """Run interactive ML prediction, XAI feature attribution, and similarity scan."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter achievement text to analyze.")
    api_url = _validated_base_url(base_url)
    payload = json.dumps({"text": text.strip()}).encode("utf-8")
    result = _request_json(
        f"{api_url}/ai/analyze",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    if (
        not isinstance(result.get("predicted_category"), str)
        or not isinstance(result.get("category_probabilities"), list)
        or not isinstance(result.get("features"), list)
    ):
        raise BackendAPIError("Backend returned an invalid AI analysis response.")
    return result


def fetch_ai_model_info(base_url: str | None = None) -> dict[str, object]:
    """Fetch trained model evaluation metrics and architecture details."""
    api_url = _validated_base_url(base_url)
    result = _request_json(f"{api_url}/ai/model-info")
    if (
        not isinstance(result.get("selected_model"), str)
        or not isinstance(result.get("models"), dict)
    ):
        raise BackendAPIError("Backend returned invalid model metadata.")
    return result
