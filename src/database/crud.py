"""CRUD operations for achievement submissions."""

from contextlib import closing
from pathlib import Path

from src.backend.schemas import PredictionResponse
from src.database.db import connect_database
from src.database.models import AchievementRecord


def create_achievement(
    database_path: str | Path,
    *,
    student_id: str,
    text: str,
    prediction: PredictionResponse | None,
) -> AchievementRecord:
    """Create a student if needed, store the achievement, and return its row."""
    predicted_category = prediction.predicted_category if prediction else None
    confidence = prediction.confidence if prediction else None

    with closing(connect_database(database_path)) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO students (student_id) VALUES (?)",
            (student_id,),
        )
        cursor = connection.execute(
            """
            INSERT INTO achievements (student_id, text, predicted_category, confidence)
            VALUES (?, ?, ?, ?)
            """,
            (student_id, text, predicted_category, confidence),
        )
        connection.commit()
        row = connection.execute(
            """
            SELECT id, student_id, text, predicted_category, confidence, created_at
            FROM achievements
            WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()

    if row is None:
        raise RuntimeError("The saved achievement could not be retrieved.")
    return AchievementRecord(**dict(row))
