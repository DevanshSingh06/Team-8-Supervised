"""Student profile, achievement timeline, and transparent suggestions."""

import pandas as pd
import streamlit as st

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from app.api_client import (
    BackendAPIError,
    fetch_student_achievements,
    get_api_base_url,
)
from app.recommendations import recommend_opportunities


def _show_profile(profile: dict[str, object]) -> None:
    achievements = profile["achievements"]
    total = int(profile["total_achievements"])
    distribution = profile["category_distribution"]

    st.subheader(f"Profile: {profile['student_id']}")
    if total == 0:
        st.info("No achievements are recorded for this student yet.")
    else:
        columns = st.columns(2)
        columns[0].metric("Total achievements", total)
        columns[1].metric("Possible duplicates", int(profile["duplicate_count"]))

        st.subheader("Category breakdown")
        category_rows = [
            {"Category": category, "Achievements": distribution.get(category, 0)}
            for category in SUPPORTED_CATEGORIES
        ]
        st.dataframe(
            pd.DataFrame(category_rows),
            hide_index=True,
            width="stretch",
        )

        st.subheader("Achievement timeline")
        for achievement in achievements:
            title = achievement.get("title") or achievement.get("predicted_category")
            created_at = achievement.get("created_at") or "Date unavailable"
            with st.expander(f"{created_at} - {title}"):
                st.write(achievement.get("raw_text") or "No text was stored.")
                st.caption(
                    f"Category: {achievement.get('predicted_category')} | "
                    f"Confidence: {achievement.get('confidence')} | "
                    f"Verification: {achievement.get('verification_status')}"
                )

    categories = {
        achievement.get("predicted_category")
        for achievement in achievements
        if isinstance(achievement, dict)
        and isinstance(achievement.get("predicted_category"), str)
    }
    st.subheader("Opportunity recommendations")
    st.caption(
        "These transparent rules use only the categories in this student's stored records. "
        "Suggestions are not rankings or guarantees."
    )
    for recommendation in recommend_opportunities(categories, total):
        st.write(f"- {recommendation}")


def render() -> None:
    """Load a student profile from the backend when requested."""
    st.title("Student Profile")
    with st.form("student_profile_lookup"):
        student_id = st.text_input("Student ID")
        submitted = st.form_submit_button("Load profile")

    if submitted:
        if not student_id.strip():
            st.error("Enter a student ID.")
        else:
            try:
                st.session_state["loaded_student_profile"] = fetch_student_achievements(
                    student_id,
                    get_api_base_url(st.session_state.get("backend_url")),
                )
                st.session_state["loaded_profile_student_id"] = student_id.strip()
            except BackendAPIError as error:
                st.error(f"Could not load this student profile: {error.detail}")

    loaded_student_id = st.session_state.get("loaded_profile_student_id")
    profile = st.session_state.get("loaded_student_profile")
    if profile and loaded_student_id == student_id.strip():
        _show_profile(profile)


render()
