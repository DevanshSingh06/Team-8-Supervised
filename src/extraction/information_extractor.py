"""Conservative regex heuristics for achievement metadata."""

import re
from typing import TypedDict


class AchievementInformation(TypedDict):
    title: str | None
    event_name: str | None
    organization: str | None
    achievement_date: str | None
    award_or_rank: str | None


EVENT_SUFFIXES = (
    "hackathon|olympiad|competition|contest|tournament|fair|symposium|"
    "conference|workshop|festival|challenge|meet|championship|summit"
)
DATE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{4}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\b(?:19|20)\d{2}\b"
    r")\b",
    re.IGNORECASE,
)
AWARD_PATTERNS = (
    r"^\s*(?:award|rank|result)\s*[:\-]\s*(.+?)\s*$",
    r"\b(?:first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:place|prize)\b",
    r"\b(?:gold|silver|bronze)\s+medal\b",
    r"\brunner[- ]up\b",
    r"\bhonou?rable mention\b",
    r"\b(?:audience choice|best [\w -]{1,40}) award\b",
    r"\b(?:overall )?(?:winner|champion|finalist)\b",
)


def _first_match(patterns: tuple[str, ...], text: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            value = match.group(1) if match.lastindex else match.group(0)
            return value.strip(" \t,.;:-")
    return None


def _extract_title(text: str) -> str | None:
    return _first_match(
        (r"^\s*(?:achievement\s+)?title\s*[:\-]\s*(.+?)\s*$",),
        text,
    )


def _extract_event_name(text: str) -> str | None:
    labeled_event = _first_match(
        (r"^\s*event(?:\s+name)?\s*[:\-]\s*(.+?)\s*$",),
        text,
    )
    if labeled_event:
        return labeled_event
    event_pattern = (
        rf"\b(?:at|during|in)\s+(?:the\s+)?"
        rf"(?P<event>(?:[A-Z0-9][\w&'’.-]*\s+){{0,6}}"
        rf"(?:{EVENT_SUFFIXES}))\b"
    )
    match = re.search(event_pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    return re.sub(r"^(?:the|a|an)\s+", "", match.group("event").strip(), flags=re.IGNORECASE)


def _extract_organization(text: str) -> str | None:
    explicit = _first_match(
        (
            r"^\s*organization\s*[:\-]\s*(.+?)\s*$",
            r"\b(?:hosted|organized|issued|awarded|sponsored|offered)\s+by\s+"
            r"([A-Z][A-Za-z0-9&'’.-]*(?:\s+[A-Z][A-Za-z0-9&'’.-]*){0,5})",
        ),
        text,
    )
    if explicit:
        return explicit
    internship = re.search(
        r"\b(?:internship|interned|placement)\s+(?:at|with)\s+"
        r"(?P<organization>[A-Z][A-Za-z0-9&'’.-]*(?:\s+[A-Z][A-Za-z0-9&'’.-]*){0,4})",
        text,
    )
    return internship.group("organization").strip() if internship else None


def extract_information(text: str) -> AchievementInformation:
    """Extract only metadata supported by text; absent fields remain `None`."""
    if not isinstance(text, str):
        raise ValueError("Achievement text must be a string.")

    award_or_rank = _first_match(AWARD_PATTERNS, text)
    date_match = DATE_PATTERN.search(text)
    return {
        "title": _extract_title(text),
        "event_name": _extract_event_name(text),
        "organization": _extract_organization(text),
        "achievement_date": date_match.group(0) if date_match else None,
        "award_or_rank": award_or_rank,
    }
