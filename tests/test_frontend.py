"""Basic tests for frontend/backend health integration."""

import json
import unittest
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from app.api_client import (
    BackendAPIError,
    check_backend_health,
    fetch_achievements,
    fetch_students,
    get_api_base_url,
    submit_achievement,
)
from app.recommendations import recommend_opportunities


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


class FakeUploadedFile:
    """Small Streamlit UploadedFile stand-in for request formatting tests."""

    def __init__(self, name: str, content_type: str, content: bytes) -> None:
        self.name = name
        self.type = content_type
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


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
    def test_dashboard_displays_backend_metrics_when_records_exist(
        self,
        urlopen: MagicMock,
    ) -> None:
        page = Path(__file__).resolve().parents[1] / "app" / "pages" / "dashboard.py"
        distribution = {
            "Hackathon": 1,
            "Competition": 0,
            "Research Publication": 0,
            "Patent": 0,
            "Certification": 0,
            "Internship": 0,
            "Project": 0,
            "Workshop": 0,
            "Sports/Cultural": 0,
            "Other": 0,
        }
        record = {
            "id": 1,
            "student_id": "student-1",
            "predicted_category": "Hackathon",
            "title": "Campus Hackathon",
            "created_at": "2026-01-01T10:00:00",
        }
        urlopen.side_effect = [
            FakeResponse(b'{"status":"ok"}'),
            FakeResponse(
                json.dumps(
                    {
                        "total_achievements": 1,
                        "unique_students": 1,
                        "duplicate_count": 0,
                        "category_distribution": distribution,
                    }
                ).encode()
            ),
            FakeResponse(
                json.dumps(
                    {"total_achievements": 1, "achievements": [record]}
                ).encode()
            ),
        ]

        app = AppTest.from_file(str(page)).run()

        self.assertFalse(app.exception)
        labels = {metric.label for metric in app.metric}
        self.assertTrue(
            {
                "Total achievements",
                "Unique students",
                "Possible duplicates",
            }.issubset(labels)
        )
        self.assertEqual(urlopen.call_count, 3)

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

    @patch.dict(
        "os.environ",
        {
            "ACHIEVEMENT_API_URL": "http://backend.test/",
            "BACKEND_URL": "",
        },
    )
    def test_api_base_url_comes_from_environment(self) -> None:
        self.assertEqual(get_api_base_url(), "http://backend.test")

    @patch.dict("os.environ", {"BACKEND_URL": "https://configured.test/"})
    def test_backend_url_environment_variable_is_supported(self) -> None:
        self.assertEqual(get_api_base_url(), "https://configured.test")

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

    @patch("app.api_client.urlopen")
    def test_submission_formats_multipart_and_parses_response(
        self,
        urlopen: MagicMock,
    ) -> None:
        result_payload = {
            "id": 12,
            "student_id": "student 1",
            "raw_text": "Won a campus hackathon.",
            "source_type": "pdf",
            "source_filename": "proof.pdf",
            "predicted_category": "Hackathon",
            "confidence": 0.91,
            "title": None,
            "event_name": None,
            "organization": None,
            "achievement_date": None,
            "award_or_rank": None,
            "is_duplicate": False,
            "duplicate_of_id": None,
            "verification_status": "unverified",
            "created_at": "2026-01-01T10:00:00",
        }
        urlopen.return_value = FakeResponse(json.dumps(result_payload).encode())
        uploaded_file = FakeUploadedFile("proof.pdf", "application/pdf", b"%PDF-test")

        result = submit_achievement(
            "student 1",
            "Won a campus hackathon.",
            uploaded_file,
            "http://backend.test",
        )

        self.assertEqual(result, result_payload)
        request = urlopen.call_args.args[0]
        self.assertIsInstance(request, Request)
        self.assertEqual(request.method, "POST")
        self.assertEqual(
            request.full_url,
            "http://backend.test/students/student%201/achievements",
        )
        self.assertTrue(request.get_header("Content-type").startswith("multipart/form-data; boundary="))
        body = request.data
        self.assertIn(b'name="text"', body)
        self.assertIn(b'name="file"; filename="proof.pdf"', body)
        self.assertIn(b"Won a campus hackathon.", body)
        self.assertIn(b"%PDF-test", body)

    def test_submission_rejects_missing_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "description or choose a file"):
            submit_achievement("student-1")

    @patch("app.api_client.urlopen")
    def test_empty_achievement_list_is_returned_without_fabricated_rows(
        self,
        urlopen: MagicMock,
    ) -> None:
        urlopen.return_value = FakeResponse(
            b'{"total_achievements":0,"achievements":[]}'
        )

        result = fetch_achievements("http://backend.test")

        self.assertEqual(result["total_achievements"], 0)
        self.assertEqual(result["achievements"], [])

    @patch("app.api_client.urlopen", side_effect=URLError("connection refused"))
    def test_api_client_reports_offline_backend(self, _: MagicMock) -> None:
        with self.assertRaises(BackendAPIError) as raised:
            fetch_achievements("http://backend.test")

        self.assertIsNone(raised.exception.status_code)
        self.assertIn("Could not connect", raised.exception.detail)

    def test_opportunity_recommendations_use_stored_categories(self) -> None:
        recommendations = recommend_opportunities(
            {"Hackathon", "Research Publication", "Patent"},
            total_achievements=3,
        )

        self.assertTrue(any("national hackathons" in item for item in recommendations))
        self.assertTrue(any("peer-reviewed" in item for item in recommendations))
        self.assertTrue(any("patent workshops" in item for item in recommendations))
        self.assertEqual(
            recommend_opportunities(set(), total_achievements=0),
            ["Submit an achievement to receive category-based opportunity suggestions."],
        )

    @patch("app.api_client.urlopen")
    def test_fetch_students_parses_directory(self, urlopen: MagicMock) -> None:
        urlopen.return_value = FakeResponse(
            json.dumps(
                {
                    "total_students": 1,
                    "students": [
                        {
                            "student_id": "12547888",
                            "student_name": "Aarav Sharma",
                            "achievement_count": 3,
                            "created_at": "2026-04-15T09:00:00+00:00",
                        }
                    ],
                }
            ).encode()
        )
        result = fetch_students("http://backend.test")
        self.assertEqual(result["total_students"], 1)
        self.assertEqual(result["students"][0]["student_id"], "12547888")

    @patch("app.api_client.urlopen", side_effect=URLError("connection refused"))
    def test_upload_and_profile_pages_preload_dropdown_options(self, _: MagicMock) -> None:
        upload_page = Path(__file__).resolve().parents[1] / "app" / "pages" / "upload.py"
        upload_app = AppTest.from_file(str(upload_page)).run()
        self.assertFalse(upload_app.exception)
        self.assertGreaterEqual(len(upload_app.selectbox), 3)
        self.assertIn("12547888 — Aarav Sharma", upload_app.selectbox[0].options)
        self.assertIn("Aarav Sharma", upload_app.selectbox[1].options)
        self.assertGreater(len(upload_app.selectbox[2].options), 5)
        self.assertIn("Other (enter custom achievement)", upload_app.selectbox[2].options)

        upload_app.selectbox[0].select("12547888 — Aarav Sharma").run()
        self.assertFalse(upload_app.exception)
        self.assertEqual(upload_app.selectbox[1].value, "Aarav Sharma")

        upload_app.selectbox[2].select("Other (enter custom achievement)").run()
        self.assertFalse(upload_app.exception)
        self.assertEqual(upload_app.text_area[0].value, "")
        self.assertEqual(len(upload_app.text_input), 1)

        profile_page = Path(__file__).resolve().parents[1] / "app" / "pages" / "profile.py"
        profile_app = AppTest.from_file(str(profile_page)).run()
        self.assertFalse(profile_app.exception)
        self.assertGreaterEqual(len(profile_app.selectbox), 2)
        self.assertIn("12547888 — Aarav Sharma", profile_app.selectbox[0].options)
        self.assertIn("Aarav Sharma", profile_app.selectbox[1].options)

    @patch("app.api_client.urlopen")
    def test_achievements_page_renders_searchable_filters(self, urlopen: MagicMock) -> None:
        achievements_page = (
            Path(__file__).resolve().parents[1] / "app" / "pages" / "achievements.py"
        )
        urlopen.return_value = FakeResponse(
            json.dumps(
                {
                    "total_achievements": 1,
                    "achievements": [
                        {
                            "id": 1,
                            "student_id": "12547888",
                            "student_name": "Aarav Sharma",
                            "raw_text": "Won first place at GreenTech Hackathon.",
                            "source_type": "text",
                            "source_filename": None,
                            "predicted_category": "Hackathon",
                            "confidence": 0.92,
                            "title": "Campus Transit Alert",
                            "event_name": "GreenTech Hackathon",
                            "organization": "Northstar University",
                            "achievement_date": "March 14, 2026",
                            "award_or_rank": "first place",
                            "is_duplicate": False,
                            "duplicate_of_id": None,
                            "verification_status": "unverified",
                            "created_at": "2026-04-15T09:00:00+00:00",
                        }
                    ],
                }
            ).encode()
        )
        achievements_app = AppTest.from_file(str(achievements_page)).run()
        self.assertFalse(achievements_app.exception)
        self.assertEqual(len(achievements_app.selectbox), 4)
        self.assertIn("12547888", achievements_app.selectbox[0].options)
        self.assertIn("Aarav Sharma", achievements_app.selectbox[1].options)

    @patch("app.api_client.urlopen", side_effect=URLError("connection refused"))
    def test_ai_insights_page_renders_without_backend(self, _: MagicMock) -> None:
        ai_page = (
            Path(__file__).resolve().parents[1] / "app" / "pages" / "ai_insights.py"
        )
        ai_app = AppTest.from_file(str(ai_page)).run()
        self.assertFalse(ai_app.exception)
        self.assertEqual(ai_app.title[0].value, "AI Intelligence & Explainability")
        self.assertGreaterEqual(len(ai_app.selectbox), 1)
        self.assertGreaterEqual(len(ai_app.text_area), 1)


if __name__ == "__main__":
    unittest.main()
