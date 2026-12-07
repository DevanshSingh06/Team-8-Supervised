"""Backend API, database, OCR, and duplicate-detection integration tests."""

from datetime import datetime
from io import BytesIO
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient
from PIL import Image

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from src.backend.main import create_app
from src.database.seed import seed_database
from src.extraction.information_extractor import extract_information
from src.ocr.image_reader import OCRUnavailableError


class BackendIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "achievements.db"
        self.client = TestClient(create_app(database_path))
        self.client.__enter__()
        self.database_path = database_path

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.temporary_directory.cleanup()

    def _submit_hackathon_text(self, student_id: str = "student-01") -> dict:
        text = (
            "Title: Campus Transit Alert\n"
            "At the GreenTech Hackathon on June 12, 2025, our team won first place. "
            "The event was hosted by Northstar University."
        )
        response = self.client.post(
            f"/students/{student_id}/achievements",
            data={"text": text},
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_information_extractor_does_not_invent_missing_fields(self) -> None:
        information = extract_information("I completed a class assignment.")

        self.assertEqual(
            information,
            {
                "title": None,
                "event_name": None,
                "organization": None,
                "achievement_date": None,
                "award_or_rank": None,
            },
        )

    def test_information_extractor_recognizes_spelled_out_placements(self) -> None:
        placements = (
            "first prize",
            "second prize",
            "third prize",
            "first place",
            "second place",
            "third place",
            "runner up",
            "finalist",
        )
        for placement in placements:
            with self.subTest(placement=placement):
                information = extract_information(
                    f"Our team received {placement} in the event."
                )
                self.assertEqual(information["award_or_rank"], placement)

    def test_text_submission_returns_real_prediction_and_persists_metadata(self) -> None:
        achievement = self._submit_hackathon_text()

        self.assertEqual(achievement["source_type"], "text")
        self.assertIsNone(achievement["source_filename"])
        self.assertIn(achievement["predicted_category"], SUPPORTED_CATEGORIES)
        self.assertIsInstance(achievement["confidence"], float)
        self.assertGreaterEqual(achievement["confidence"], 0.0)
        self.assertLessEqual(achievement["confidence"], 1.0)
        self.assertEqual(achievement["title"], "Campus Transit Alert")
        self.assertEqual(achievement["event_name"], "GreenTech Hackathon")
        self.assertEqual(achievement["organization"], "Northstar University")
        self.assertEqual(achievement["achievement_date"], "June 12, 2025")
        self.assertEqual(achievement["award_or_rank"], "first place")
        self.assertFalse(achievement["is_duplicate"])
        self.assertIsNone(achievement["duplicate_of_id"])
        self.assertEqual(achievement["verification_status"], "unverified")
        datetime.fromisoformat(achievement["created_at"])

        connection = sqlite3.connect(self.database_path)
        try:
            row = connection.execute(
                """
                SELECT student_id, raw_text, predicted_category, confidence,
                       is_duplicate, verification_status
                FROM achievements
                WHERE id = ?
                """,
                (achievement["id"],),
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row[0], "student-01")
        self.assertEqual(row[1], achievement["raw_text"])
        self.assertEqual(row[2], achievement["predicted_category"])
        self.assertEqual(row[3], achievement["confidence"])
        self.assertEqual(row[4:], (0, "unverified"))

    def test_pdf_upload_extracts_text_and_stores_source(self) -> None:
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "Our team won the civic innovation hackathon with a transit alert prototype.",
        )
        pdf_bytes = document.tobytes()
        document.close()

        response = self.client.post(
            "/students/student-pdf/achievements",
            files={"file": ("award.pdf", pdf_bytes, "application/pdf")},
        )

        self.assertEqual(response.status_code, 201, response.text)
        achievement = response.json()
        self.assertEqual(achievement["source_type"], "pdf")
        self.assertEqual(achievement["source_filename"], "award.pdf")
        self.assertIn("civic innovation hackathon", achievement["raw_text"])
        self.assertEqual(achievement["verification_status"], "unverified")

    def test_text_and_file_can_be_submitted_together(self) -> None:
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "At the GreenTech Hackathon, our team won first place.")
        pdf_bytes = document.tobytes()
        document.close()

        response = self.client.post(
            "/students/student-both/achievements",
            data={"text": "Title: Campus Transit Alert"},
            files={"file": ("award.pdf", pdf_bytes, "application/pdf")},
        )

        self.assertEqual(response.status_code, 201, response.text)
        self.assertIn("Title: Campus Transit Alert", response.json()["raw_text"])
        self.assertIn("GreenTech Hackathon", response.json()["raw_text"])
        self.assertEqual(response.json()["source_type"], "pdf")

    def test_repeated_submission_is_flagged_as_duplicate(self) -> None:
        first = self._submit_hackathon_text()
        second = self._submit_hackathon_text()

        self.assertFalse(first["is_duplicate"])
        self.assertTrue(second["is_duplicate"])
        self.assertEqual(second["duplicate_of_id"], first["id"])

    def test_invalid_missing_and_unsupported_inputs_return_400(self) -> None:
        missing = self.client.post("/students/student-01/achievements", data={})
        blank = self.client.post(
            "/students/student-01/achievements",
            data={"text": "!!!"},
        )
        unsupported = self.client.post(
            "/students/student-01/achievements",
            files={"file": ("notes.txt", b"not an allowed document", "text/plain")},
        )
        corrupted = self.client.post(
            "/students/student-01/achievements",
            files={"file": ("broken.pdf", b"%PDF-corrupt", "application/pdf")},
        )
        corrupted_image = self.client.post(
            "/students/student-01/achievements",
            files={
                "file": (
                    "broken.png",
                    b"\x89PNG\r\n\x1a\nnot-a-valid-image",
                    "image/png",
                )
            },
        )
        empty_file = self.client.post(
            "/students/student-01/achievements",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )

        self.assertEqual(missing.status_code, 400)
        self.assertEqual(blank.status_code, 400)
        self.assertEqual(unsupported.status_code, 400)
        self.assertEqual(corrupted.status_code, 400)
        self.assertEqual(corrupted_image.status_code, 400)
        self.assertEqual(empty_file.status_code, 400)

    def test_missing_tesseract_returns_clear_service_unavailable(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (20, 20), "white").save(image_buffer, format="PNG")

        with patch(
            "src.backend.routes.read_image",
            side_effect=OCRUnavailableError("Tesseract is unavailable."),
        ):
            response = self.client.post(
                "/students/student-image/achievements",
                files={"file": ("scan.png", image_buffer.getvalue(), "image/png")},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("Tesseract is unavailable", response.json()["detail"])

    def test_student_lists_and_analytics_use_database_counts(self) -> None:
        first = self._submit_hackathon_text()
        self._submit_hackathon_text()

        student_response = self.client.get("/students/student-01/achievements")
        self.assertEqual(student_response.status_code, 200)
        student_data = student_response.json()
        self.assertEqual(student_data["total_achievements"], 2)
        self.assertEqual(student_data["duplicate_count"], 1)
        self.assertEqual(student_data["category_distribution"]["Hackathon"], 2)
        self.assertEqual(len(student_data["achievements"]), 2)

        all_response = self.client.get("/achievements")
        filtered_response = self.client.get("/achievements", params={"category": "Hackathon"})
        self.assertEqual(all_response.json()["total_achievements"], 2)
        self.assertEqual(filtered_response.json()["total_achievements"], 2)
        self.assertEqual(
            self.client.get("/achievements", params={"category": "unknown"}).status_code,
            400,
        )

        analytics = self.client.get("/analytics/summary")
        self.assertEqual(analytics.status_code, 200)
        summary = analytics.json()
        self.assertEqual(summary["total_achievements"], 2)
        self.assertEqual(summary["unique_students"], 1)
        self.assertEqual(summary["duplicate_count"], 1)
        self.assertEqual(summary["category_distribution"]["Hackathon"], 2)
        self.assertEqual(first["predicted_category"], "Hackathon")

    def test_student_name_persistence_and_directory_endpoint(self) -> None:
        response = self.client.post(
            "/students/12547888/achievements",
            data={
                "student_name": "Aarav Sharma",
                "text": "Title: Campus Transit Alert\nWon first place at GreenTech Hackathon.",
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        payload = response.json()
        self.assertEqual(payload["student_id"], "12547888")
        self.assertEqual(payload["student_name"], "Aarav Sharma")

        directory_response = self.client.get("/students")
        self.assertEqual(directory_response.status_code, 200)
        directory = directory_response.json()
        self.assertEqual(directory["total_students"], 1)
        self.assertEqual(directory["students"][0]["student_id"], "12547888")
        self.assertEqual(directory["students"][0]["student_name"], "Aarav Sharma")
        self.assertEqual(directory["students"][0]["achievement_count"], 1)

        profile_response = self.client.get("/students/12547888/achievements")
        self.assertEqual(profile_response.status_code, 200)
        self.assertEqual(profile_response.json()["student_name"], "Aarav Sharma")

    def test_synthetic_seed_populates_12_prefixed_students_and_is_idempotent(self) -> None:
        inserted = seed_database(self.database_path)
        self.assertGreaterEqual(inserted, 20)
        self.assertEqual(seed_database(self.database_path), 0)

        directory = self.client.get("/students").json()
        self.assertGreaterEqual(directory["total_students"], 10)
        for student in directory["students"]:
            self.assertTrue(student["student_id"].startswith("12"))
            self.assertTrue(student["student_name"])
        self.assertTrue(
            any(student["student_id"] == "12547888" for student in directory["students"])
        )

    def test_ai_analyze_and_model_info_endpoints(self) -> None:
        self._submit_hackathon_text("12547888")

        analyze_response = self.client.post(
            "/ai/analyze",
            json={
                "text": (
                    "Title: Campus Transit Alert\n"
                    "At the GreenTech Hackathon on June 12, 2025, our team won first place."
                )
            },
        )
        self.assertEqual(analyze_response.status_code, 200, analyze_response.text)
        analysis = analyze_response.json()
        self.assertEqual(analysis["predicted_category"], "Hackathon")
        self.assertEqual(len(analysis["category_probabilities"]), len(SUPPORTED_CATEGORIES))
        self.assertGreater(len(analysis["features"]), 0)
        self.assertNotIn("at", [f["feature"] for f in analysis["features"]])
        self.assertNotIn("the", [f["feature"] for f in analysis["features"]])
        self.assertGreater(len(analysis["supporting_features"]), 0)
        self.assertGreater(len(analysis["token_highlights"]), 0)
        self.assertIn("runner_up_category", analysis["contrastive"])
        self.assertGreater(len(analysis["counterfactual"]["masked_words"]), 0)
        self.assertGreater(analysis["counterfactual"]["probability_drop"], 0.0)
        self.assertIn("decision_score", analysis["decision_math"])
        self.assertEqual(analysis["extracted_information"]["event_name"], "GreenTech Hackathon")
        self.assertGreater(len(analysis["similar_achievements"]), 0)

        model_info_response = self.client.get("/ai/model-info")
        self.assertEqual(model_info_response.status_code, 200)
        model_info = model_info_response.json()
        self.assertIn(model_info["selected_model"], model_info["models"])
        self.assertEqual(model_info["dataset_rows"], 300)


if __name__ == "__main__":
    unittest.main()
