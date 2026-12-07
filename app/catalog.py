"""Pre-loaded and backend-merged lookup catalogs for searchable dropdowns."""

from __future__ import annotations

from dataclasses import dataclass

from app.api_client import BackendAPIError, fetch_achievements, fetch_students
from src.database.seed import SYNTHETIC_ACHIEVEMENTS, SYNTHETIC_STUDENTS


@dataclass(frozen=True)
class StudentDirectory:
    """Merged student registration numbers and names for dropdown controls."""

    reg_numbers: list[str]
    student_names: list[str]
    reg_to_name: dict[str, str]
    name_to_regs: dict[str, list[str]]


@dataclass(frozen=True)
class AchievementPreset:
    """Pre-loaded achievement entry for searchable dropdown selection."""

    label: str
    raw_text: str


def load_student_directory(
    base_url: str | None = None,
    *,
    include_synthetic_defaults: bool = True,
) -> StudentDirectory:
    """Merge live backend students with pre-loaded synthetic registration records."""
    reg_to_name: dict[str, str] = {}
    all_regs: set[str] = set()

    if include_synthetic_defaults:
        for entry in SYNTHETIC_STUDENTS:
            reg = entry["student_id"]
            all_regs.add(reg)
            reg_to_name[reg] = entry["student_name"]

    try:
        response = fetch_students(base_url)
        for student in response.get("students", []):
            reg = student.get("student_id")
            if not isinstance(reg, str) or not reg.strip():
                continue
            reg = reg.strip()
            all_regs.add(reg)
            name = student.get("student_name")
            if isinstance(name, str) and name.strip():
                reg_to_name[reg] = name.strip()
    except BackendAPIError:
        pass

    reg_numbers = sorted(all_regs)
    name_to_regs: dict[str, list[str]] = {}
    for reg in reg_numbers:
        name = reg_to_name.get(reg)
        if name:
            name_to_regs.setdefault(name, []).append(reg)

    student_names = sorted(name_to_regs.keys())
    return StudentDirectory(
        reg_numbers=reg_numbers,
        student_names=student_names,
        reg_to_name=reg_to_name,
        name_to_regs=name_to_regs,
    )


def load_achievement_presets(base_url: str | None = None) -> list[AchievementPreset]:
    """Return unique achievement presets merged from live records and synthetic seeds."""
    seen_texts: set[str] = set()
    presets: list[AchievementPreset] = []

    def _add(label: str, raw_text: str) -> None:
        normalized_text = " ".join(raw_text.split()).strip()
        if not normalized_text or normalized_text in seen_texts:
            return
        seen_texts.add(normalized_text)
        presets.append(AchievementPreset(label=label, raw_text=raw_text.strip()))

    try:
        response = fetch_achievements(base_url)
        for record in response.get("achievements", []):
            raw_text = record.get("raw_text")
            if not isinstance(raw_text, str) or not raw_text.strip():
                continue
            title = record.get("title") or record.get("predicted_category") or "Achievement"
            category = record.get("predicted_category")
            label = f"{title} ({category})" if category else str(title)
            _add(label, raw_text)
    except BackendAPIError:
        pass

    for item in SYNTHETIC_ACHIEVEMENTS:
        _add(item["title"], item["raw_text"])

    return presets
