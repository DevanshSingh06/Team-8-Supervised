"""Basic tests for frontend/backend health integration."""

import json
import unittest
from pathlib import Path
from urllib.error import URLError
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from app.api_client import check_backend_health, get_api_base_url


class FakeResponse:
    """Minimal context-managed HTTP response for health-check tests."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


class FrontendHealthTests(unittest.TestCase):
    @patch("app.api_client.urlopen", side_effect=URLError("connection refused"))
    def test_dashboard_renders_without_backend(self, _: MagicMock) -> None:
        script = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
        app = AppTest.from_file(str(script)).run()

        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Student Achievement Dashboard")
        self.assertTrue(any(metric.label == "Achievements recorded" for metric in app.metric))
        self.assertTrue(app.warning)

    @patch("app.api_client.urlopen")
    def test_health_check_reports_success(self, urlopen: MagicMock) -> None:
        urlopen.return_value = FakeResponse(b'{"status":"ok"}')

        available, message = check_backend_health("http://backend.test/")

        self.assertTrue(available)
        self.assertIn("Connected", message)
        urlopen.assert_called_once_with(
            "http://backend.test/health",
            timeout=3,
        )

    @patch("app.api_client.urlopen", side_effect=URLError("connection refused"))
    def test_health_check_reports_connection_failure(self, _: object) -> None:
        available, message = check_backend_health("http://backend.test")

        self.assertFalse(available)
        self.assertIn("Could not connect", message)

    @patch.dict("os.environ", {"ACHIEVEMENT_API_URL": "http://backend.test/"})
    def test_api_base_url_comes_from_environment(self) -> None:
        self.assertEqual(get_api_base_url(), "http://backend.test")

    def test_unexpected_health_json_is_reported(self) -> None:
        with patch(
            "app.api_client.urlopen",
            return_value=FakeResponse(json.dumps({"status": "starting"}).encode()),
        ):
            available, message = check_backend_health("http://backend.test")

        self.assertFalse(available)
        self.assertIn("unexpected response", message)

    def test_invalid_backend_url_is_reported(self) -> None:
        available, message = check_backend_health("not-a-url")

        self.assertFalse(available)
        self.assertIn("absolute HTTP or HTTPS URL", message)


if __name__ == "__main__":
    unittest.main()
