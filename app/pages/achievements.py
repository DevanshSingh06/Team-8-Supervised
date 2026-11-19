"""History of achievement records persisted by the backend."""

import pandas as pd
import streamlit as st

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from app.api_client import BackendAPIError, fetch_achievements, get_api_base_url

DISPLAY_FIELDS = (
    "id",
    "student_id",
    "predicted_category",
    "confidence",
    "source_type",
    "verification_status",
    "is_duplicate",
    "duplicate_of_id",
    "title",
    "event_name",
    "organization",
    "achievement_date",
    "award_or_rank",
    "text_preview",
)


def _text_preview(value: object, max_length: int = 180) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= max_length else f"{text[:max_length - 3]}..."


def render() -> None:
    """Fetch and display records with an API-backed category filter."""
    st.title("Achievement History")
    selected_category = st.selectbox(
        "Filter by predicted category",
        ["All", *SUPPORTED_CATEGORIES],
    )
    category = None if selected_category == "All" else selected_category

    try:
        response = fetch_achievements(
            get_api_base_url(st.session_state.get("backend_url")),
            category=category,
        )
    except BackendAPIError as error:
        st.error(f"Could not load achievement history: {error.detail}")
        return

    records = response["achievements"]
    if not records:
        if category:
            st.info(f"No stored achievements match the {category} filter.")
        else:
            st.info("No achievements have been submitted yet.")
        return

    st.caption(f"{response['total_achievements']} stored achievement(s).")
    rows = []
    for record in records:
        row = {field: record.get(field) for field in DISPLAY_FIELDS if field != "text_preview"}
        row["text_preview"] = _text_preview(record.get("raw_text"))
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    for record in records:
        title = record.get("title") or record.get("predicted_category") or "Achievement"
        with st.expander(f"ID {record.get('id')} - {title}"):
            st.write(record.get("raw_text") or "No text was stored.")
            if record.get("source_filename"):
                st.caption(f"Source file: {record['source_filename']}")
            st.caption(
                f"Created: {record.get('created_at')} · "
                f"Confidence: {record.get('confidence')}"
            )


render()
