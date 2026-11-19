"""Small HTTP client helpers for the FastAPI backend."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
HEALTH_TIMEOUT_SECONDS = 3


def get_api_base_url() -> str:
    """Return the configured backend URL without a trailing slash."""
    configured_url = os.environ.get("ACHIEVEMENT_API_URL", DEFAULT_API_BASE_URL)
    return configured_url.strip().rstrip("/") or DEFAULT_API_BASE_URL


def check_backend_health(base_url: str | None = None) -> tuple[bool, str]:
    """Check the backend health endpoint and return a user-readable status."""
    api_url = (base_url or get_api_base_url()).strip().rstrip("/")
    parsed_url = urlsplit(api_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        return False, "Backend URL must be an absolute HTTP or HTTPS URL."

    try:
        with urlopen(
            f"{api_url}/health",
            timeout=HEALTH_TIMEOUT_SECONDS,
        ) as response:
            payload = json.loads(response.read())
    except HTTPError as error:
        return False, f"Backend health check returned HTTP {error.code}."
    except (URLError, TimeoutError) as error:
        return False, f"Could not connect to the backend at {api_url}: {error}."
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False, "Backend returned an unreadable health response."

    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return False, "Backend health endpoint returned an unexpected response."
    return True, "Connected to the FastAPI backend."
