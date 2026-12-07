"""SQLite connection and schema management."""

import os
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "achievements.db"
DATABASE_PATH_ENVIRONMENT_VARIABLE = "ACHIEVEMENT_DB_PATH"


def resolve_database_path(database_path: str | Path | None = None) -> str | Path:
    """Resolve an explicit path, the environment override, or the project default."""
    if database_path is not None:
        return database_path
    configured_path = os.environ.get(DATABASE_PATH_ENVIRONMENT_VARIABLE, "").strip()
    return Path(configured_path) if configured_path else DEFAULT_DATABASE_PATH


def connect_database(database_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign-key enforcement enabled."""
    resolved_path = resolve_database_path(database_path)
    path = Path(resolved_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(database_path: str | Path | None = None) -> None:
    """Create the student and achievement tables if they do not exist."""
    connection = connect_database(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                student_name TEXT,
                created_at TEXT NOT NULL
                    DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );

            CREATE TABLE IF NOT EXISTS achievements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL REFERENCES students(student_id),
                raw_text TEXT NOT NULL CHECK (length(trim(raw_text)) > 0),
                source_type TEXT NOT NULL CHECK (source_type IN ('text', 'pdf', 'image')),
                source_filename TEXT,
                predicted_category TEXT,
                confidence REAL CHECK (
                    confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)
                ),
                title TEXT,
                event_name TEXT,
                organization TEXT,
                achievement_date TEXT,
                award_or_rank TEXT,
                is_duplicate INTEGER NOT NULL DEFAULT 0 CHECK (is_duplicate IN (0, 1)),
                duplicate_of_id INTEGER REFERENCES achievements(id) ON DELETE SET NULL,
                verification_status TEXT NOT NULL DEFAULT 'unverified',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_achievements_student_id
                ON achievements(student_id);
            CREATE INDEX IF NOT EXISTS idx_achievements_category
                ON achievements(predicted_category);
            CREATE INDEX IF NOT EXISTS idx_achievements_duplicate_of_id
                ON achievements(duplicate_of_id);
            """
        )
        student_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(students)").fetchall()
        }
        if "student_name" not in student_columns:
            connection.execute("ALTER TABLE students ADD COLUMN student_name TEXT")
        connection.commit()
    finally:
        connection.close()
