"""History of achievement records persisted by the backend."""

import pandas as pd
import streamlit as st

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from app.api_client import BackendAPIError, fetch_achievements, get_api_base_url
from app.theme import apply_custom_theme

DISPLAY_FIELDS = (
    "id",
    "student_id",
    "student_name",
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


def _achievement_label(record: dict[str, object]) -> str:
    title = record.get("title") or record.get("predicted_category") or "Achievement"
    return f"{title} (#{record.get('id')})"


def render() -> None:
    """Fetch and display records with searchable Reg Number, Name, Achievement, and Category filters."""
    apply_custom_theme()
    st.title("Achievement History")
    st.caption(
        "Filter stored achievements using the searchable dropdowns below "
        "(type `12` in Registration Number, or search by Student Name, Achievement, or Category)."
    )

    col_reg, col_name, col_ach, col_cat = st.columns(4)
    with col_cat:
        selected_category = st.selectbox(
            "Category",
            ["All", *SUPPORTED_CATEGORIES],
            filter_mode="contains",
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

    reg_options = sorted(
        {
            str(record["student_id"])
            for record in records
            if record.get("student_id")
        }
    )
    name_options = sorted(
        {
            str(record["student_name"])
            for record in records
            if record.get("student_name")
        }
    )
    achievement_options = [_achievement_label(record) for record in records]

    with col_reg:
        selected_reg = st.selectbox(
            "Registration Number",
            ["All", *reg_options],
            filter_mode="contains",
        )
    with col_name:
        selected_name = st.selectbox(
            "Student Name",
            ["All", *name_options],
            filter_mode="contains",
        )
    with col_ach:
        selected_achievement = st.selectbox(
            "Achievement",
            ["All", *achievement_options],
            filter_mode="contains",
        )

    filtered_records = [
        record
        for record in records
        if (selected_reg == "All" or str(record.get("student_id")) == selected_reg)
        and (selected_name == "All" or str(record.get("student_name") or "") == selected_name)
        and (selected_achievement == "All" or _achievement_label(record) == selected_achievement)
    ]

    if not filtered_records:
        st.info("No stored achievements match the selected filters.")
        return

    st.caption(
        f"Showing {len(filtered_records)} of {response['total_achievements']} stored achievement(s)."
    )
    rows = []
    for record in filtered_records:
        row = {field: record.get(field) for field in DISPLAY_FIELDS if field != "text_preview"}
        row["text_preview"] = _text_preview(record.get("raw_text"))
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    for record in filtered_records:
        title = record.get("title") or record.get("predicted_category") or "Achievement"
        student_label = (
            f"{record['student_name']} ({record.get('student_id')})"
            if record.get("student_name")
            else str(record.get("student_id"))
        )
        with st.expander(f"ID {record.get('id')} - {title} · {student_label}"):
            st.write(record.get("raw_text") or "No text was stored.")
            if record.get("source_filename"):
                st.caption(f"Source file: {record['source_filename']}")
            st.caption(
                f"Student: {student_label} · "
                f"Category: {record.get('predicted_category')} · "
                f"Confidence: {record.get('confidence')} · "
                f"Created: {record.get('created_at')}"
            )


render()
