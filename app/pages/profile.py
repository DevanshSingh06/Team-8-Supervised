"""Student profile, achievement timeline, and transparent suggestions."""

import pandas as pd
import streamlit as st

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from app.api_client import (
    BackendAPIError,
    fetch_student_achievements,
    get_api_base_url,
)
from app.catalog import load_student_directory
from app.recommendations import recommend_opportunities
from app.theme import apply_custom_theme


def _show_profile(profile: dict[str, object]) -> None:
    achievements = profile["achievements"]
    total = int(profile["total_achievements"])
    distribution = profile["category_distribution"]
    student_name = profile.get("student_name")
    student_id = profile["student_id"]

    heading = f"{student_name} ({student_id})" if student_name else str(student_id)
    st.subheader(f"Profile: {heading}")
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
            if distribution.get(category, 0) > 0
        ]
        if not category_rows:
            category_rows = [
                {"Category": category, "Achievements": 0}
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
    apply_custom_theme()
    st.title("Student Profile")
    st.caption(
        "Type `12` in Registration Number or search by Student Name to load a student's profile."
    )

    base_url = get_api_base_url(st.session_state.get("backend_url"))
    directory = load_student_directory(base_url)

    reg_col, name_col = st.columns(2)
    with reg_col:
        selected_reg = st.selectbox(
            "Registration Number (Student ID)",
            options=directory.reg_numbers,
            index=None,
            format_func=lambda reg: (
                f"{reg} — {directory.reg_to_name[reg]}"
                if reg in directory.reg_to_name
                else str(reg)
            ),
            placeholder="Type 12... to search registration numbers",
            accept_new_options=True,
            filter_mode="contains",
            key="profile_reg_number",
        )
    with name_col:
        selected_name = st.selectbox(
            "Or search by Student Name",
            options=directory.student_names,
            index=None,
            placeholder="Type student name to search...",
            filter_mode="contains",
            key="profile_student_name",
        )

    if selected_name != st.session_state.get("_last_profile_name"):
        st.session_state["_last_profile_name"] = selected_name
        if isinstance(selected_name, str) and selected_name in directory.name_to_regs:
            matching_regs = directory.name_to_regs[selected_name]
            if matching_regs:
                selected_reg = matching_regs[0]

    target_student_id = selected_reg.strip() if isinstance(selected_reg, str) else ""
    if not target_student_id and isinstance(selected_name, str):
        matching_regs = directory.name_to_regs.get(selected_name, [])
        if matching_regs:
            target_student_id = matching_regs[0]

    submitted = st.button("Load profile", type="primary")
    auto_load = (
        bool(target_student_id)
        and target_student_id != st.session_state.get("loaded_profile_student_id")
    )

    if submitted or auto_load:
        if not target_student_id:
            if submitted:
                st.error("Select or enter a registration number or student name.")
        else:
            try:
                st.session_state["loaded_student_profile"] = fetch_student_achievements(
                    target_student_id,
                    base_url,
                )
                st.session_state["loaded_profile_student_id"] = target_student_id
            except BackendAPIError as error:
                st.error(f"Could not load this student profile: {error.detail}")

    loaded_student_id = st.session_state.get("loaded_profile_student_id")
    profile = st.session_state.get("loaded_student_profile")
    if profile and loaded_student_id and loaded_student_id == target_student_id:
        _show_profile(profile)


render()
