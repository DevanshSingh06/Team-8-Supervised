"""CRUD operations for students and achievement records."""

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from src.database.db import connect_database
from src.database.models import AchievementRecord, SourceType

RECORD_COLUMNS = """
    id, student_id, raw_text, source_type, source_filename,
    predicted_category, confidence, title, event_name, organization,
    achievement_date, award_or_rank, is_duplicate, duplicate_of_id,
    verification_status, created_at
"""


def _record_from_row(row: sqlite3.Row) -> AchievementRecord:
    record = dict(row)
    record["is_duplicate"] = bool(record["is_duplicate"])
    return AchievementRecord(**record)


def create_achievement(
    database_path: str | Path | None,
    *,
    student_id: str,
    raw_text: str,
    source_type: SourceType,
    source_filename: str | None,
    predicted_category: str,
    confidence: float,
    title: str | None,
    event_name: str | None,
    organization: str | None,
    achievement_date: str | None,
    award_or_rank: str | None,
    is_duplicate: bool,
    duplicate_of_id: int | None,
) -> AchievementRecord:
    """Create the student if needed, store one achievement, and return it."""
    created_at = datetime.now(timezone.utc).isoformat()
    connection = connect_database(database_path)
    try:
        connection.execute(
            "INSERT OR IGNORE INTO students (student_id) VALUES (?)",
            (student_id,),
        )
        cursor = connection.execute(
            """
            INSERT INTO achievements (
                student_id, raw_text, source_type, source_filename,
                predicted_category, confidence, title, event_name, organization,
                achievement_date, award_or_rank, is_duplicate, duplicate_of_id,
                verification_status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unverified', ?)
            """,
            (
                student_id,
                raw_text,
                source_type,
                source_filename,
                predicted_category,
                confidence,
                title,
                event_name,
                organization,
                achievement_date,
                award_or_rank,
                int(is_duplicate),
                duplicate_of_id,
                created_at,
            ),
        )
        row = connection.execute(
            f"SELECT {RECORD_COLUMNS} FROM achievements WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        connection.commit()
    finally:
        connection.close()

    if row is None:
        raise RuntimeError("The saved achievement could not be retrieved.")
    return _record_from_row(row)


def list_achievements_for_student(
    database_path: str | Path | None,
    student_id: str,
) -> list[AchievementRecord]:
    """Return one student's achievements, newest first."""
    connection = connect_database(database_path)
    try:
        rows = connection.execute(
            f"""
            SELECT {RECORD_COLUMNS}
            FROM achievements
            WHERE student_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (student_id,),
        ).fetchall()
    finally:
        connection.close()
    return [_record_from_row(row) for row in rows]


def list_all_achievements(
    database_path: str | Path | None,
    category: str | None = None,
) -> list[AchievementRecord]:
    """Return all achievements, optionally filtered by predicted category."""
    connection = connect_database(database_path)
    try:
        if category is None:
            rows = connection.execute(
                f"SELECT {RECORD_COLUMNS} FROM achievements ORDER BY created_at DESC, id DESC"
            ).fetchall()
        else:
            rows = connection.execute(
                f"""
                SELECT {RECORD_COLUMNS}
                FROM achievements
                WHERE predicted_category = ?
                ORDER BY created_at DESC, id DESC
                """,
                (category,),
            ).fetchall()
    finally:
        connection.close()
    return [_record_from_row(row) for row in rows]


def _category_distribution(
    connection: sqlite3.Connection,
    *,
    student_id: str | None = None,
) -> dict[str, int]:
    distribution = {category: 0 for category in SUPPORTED_CATEGORIES}
    if student_id is None:
        rows = connection.execute(
            """
            SELECT predicted_category, COUNT(*) AS count
            FROM achievements
            WHERE predicted_category IS NOT NULL
            GROUP BY predicted_category
            """
        ).fetchall()
    else:
        rows = connection.execute(
            """
            SELECT predicted_category, COUNT(*) AS count
            FROM achievements
            WHERE student_id = ? AND predicted_category IS NOT NULL
            GROUP BY predicted_category
            """,
            (student_id,),
        ).fetchall()
    for row in rows:
        distribution[row["predicted_category"]] = int(row["count"])
    return distribution


def get_student_summary(
    database_path: str | Path | None,
    student_id: str,
) -> dict[str, Any]:
    """Return real achievement, category, and duplicate counts for a student."""
    connection = connect_database(database_path)
    try:
        row = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN is_duplicate = 1 THEN 1 ELSE 0 END) AS duplicates
            FROM achievements
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()
        distribution = _category_distribution(connection, student_id=student_id)
    finally:
        connection.close()
    return {
        "total_achievements": int(row["total"] or 0),
        "category_distribution": distribution,
        "duplicate_count": int(row["duplicates"] or 0),
    }


def get_analytics_summary(database_path: str | Path | None) -> dict[str, Any]:
    """Return global achievement, category, student, and duplicate counts."""
    connection = connect_database(database_path)
    try:
        row = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   COUNT(DISTINCT student_id) AS unique_students,
                   SUM(CASE WHEN is_duplicate = 1 THEN 1 ELSE 0 END) AS duplicates
            FROM achievements
            """
        ).fetchone()
        distribution = _category_distribution(connection)
    finally:
        connection.close()
    return {
        "total_achievements": int(row["total"] or 0),
        "category_distribution": distribution,
        "unique_students": int(row["unique_students"] or 0),
        "duplicate_count": int(row["duplicates"] or 0),
    }
