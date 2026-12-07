"""CRUD operations for students and achievement records."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from src.database.db import connect_database
from src.database.models import AchievementRecord, SourceType, StudentRecord

RECORD_COLUMNS = """
    achievements.id,
    achievements.student_id,
    students.student_name AS student_name,
    achievements.raw_text,
    achievements.source_type,
    achievements.source_filename,
    achievements.predicted_category,
    achievements.confidence,
    achievements.title,
    achievements.event_name,
    achievements.organization,
    achievements.achievement_date,
    achievements.award_or_rank,
    achievements.is_duplicate,
    achievements.duplicate_of_id,
    achievements.verification_status,
    achievements.created_at
"""


def _record_from_row(row: sqlite3.Row) -> AchievementRecord:
    record = dict(row)
    record["is_duplicate"] = bool(record["is_duplicate"])
    return AchievementRecord(**record)


def _normalize_optional_name(student_name: str | None) -> str | None:
    if student_name is None:
        return None
    cleaned = " ".join(student_name.split()).strip()
    return cleaned or None


def create_achievement(
    database_path: str | Path | None,
    *,
    student_id: str,
    student_name: str | None = None,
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
    created_at: str | None = None,
) -> AchievementRecord:
    """Create the student if needed, store one achievement, and return it."""
    resolved_created_at = created_at or datetime.now(timezone.utc).isoformat()
    cleaned_name = _normalize_optional_name(student_name)
    connection = connect_database(database_path)
    try:
        connection.execute(
            "INSERT OR IGNORE INTO students (student_id, student_name) VALUES (?, ?)",
            (student_id, cleaned_name),
        )
        if cleaned_name is not None:
            connection.execute(
                "UPDATE students SET student_name = ? WHERE student_id = ?",
                (cleaned_name, student_id),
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
                resolved_created_at,
            ),
        )
        row = connection.execute(
            f"""
            SELECT {RECORD_COLUMNS}
            FROM achievements
            LEFT JOIN students ON achievements.student_id = students.student_id
            WHERE achievements.id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()
        connection.commit()
    finally:
        connection.close()

    if row is None:
        raise RuntimeError("The saved achievement could not be retrieved.")
    return _record_from_row(row)


def list_students(database_path: str | Path | None) -> list[StudentRecord]:
    """Return all registered students ordered by registration number."""
    connection = connect_database(database_path)
    try:
        rows = connection.execute(
            """
            SELECT students.student_id,
                   students.student_name,
                   COUNT(achievements.id) AS achievement_count,
                   students.created_at
            FROM students
            LEFT JOIN achievements ON achievements.student_id = students.student_id
            GROUP BY students.student_id, students.student_name, students.created_at
            ORDER BY students.student_id ASC
            """
        ).fetchall()
    finally:
        connection.close()
    return [
        StudentRecord(
            student_id=row["student_id"],
            student_name=row["student_name"],
            achievement_count=int(row["achievement_count"] or 0),
            created_at=row["created_at"],
        )
        for row in rows
    ]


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
            LEFT JOIN students ON achievements.student_id = students.student_id
            WHERE achievements.student_id = ?
            ORDER BY achievements.created_at DESC, achievements.id DESC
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
                f"""
                SELECT {RECORD_COLUMNS}
                FROM achievements
                LEFT JOIN students ON achievements.student_id = students.student_id
                ORDER BY achievements.created_at DESC, achievements.id DESC
                """
            ).fetchall()
        else:
            rows = connection.execute(
                f"""
                SELECT {RECORD_COLUMNS}
                FROM achievements
                LEFT JOIN students ON achievements.student_id = students.student_id
                WHERE achievements.predicted_category = ?
                ORDER BY achievements.created_at DESC, achievements.id DESC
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
        student_row = connection.execute(
            "SELECT student_name FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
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
        "student_name": student_row["student_name"] if student_row else None,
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
