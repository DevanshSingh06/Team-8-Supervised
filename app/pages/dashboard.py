"""Dashboard backed by persisted FastAPI achievement records."""

import pandas as pd
import streamlit as st

from achievement_platform.dataset.loader import SUPPORTED_CATEGORIES
from app.api_client import (
    BackendAPIError,
    check_backend_health,
    fetch_achievements,
    fetch_analytics_summary,
    get_api_base_url,
)
from app.theme import apply_custom_theme


def render() -> None:
    """Display backend status and real global achievement metrics."""
    apply_custom_theme()
    st.title("Student Achievement Dashboard")
    st.caption("A central view of submitted student achievements.")

    base_url = get_api_base_url(st.session_state.get("backend_url"))
    api_online, api_message = check_backend_health(base_url)
    if not api_online:
        st.metric("Backend status", "Offline")
        st.metric("Achievements recorded", "Unavailable")
        st.warning(api_message)
        st.info("Start the FastAPI backend to load achievement analytics.")
        return

    st.metric("Backend status", "Online")
    st.success(api_message)
    try:
        summary = fetch_analytics_summary(base_url)
        achievement_list = fetch_achievements(base_url)
    except BackendAPIError as error:
        st.metric("Achievements recorded", "Unavailable")
        st.error(f"Could not load dashboard data: {error.detail}")
        return

    total = int(summary["total_achievements"])
    listed_total = int(achievement_list["total_achievements"])
    records = achievement_list["achievements"]
    if total == 0 and listed_total == 0 and not records:
        st.info("No achievements have been submitted yet. Submit one to begin building analytics.")
        return
    if total != listed_total or not records:
        st.warning("The analytics and achievement list returned inconsistent totals. Refresh to retry.")
        return

    columns = st.columns(3)
    columns[0].metric("Total achievements", total)
    columns[1].metric("Unique students", int(summary["unique_students"]))
    columns[2].metric("Possible duplicates", int(summary["duplicate_count"]))

    st.subheader("Category distribution")
    distribution = summary["category_distribution"]
    chart_data = pd.DataFrame(
        {
            "Achievements": [
                distribution.get(category, 0) for category in SUPPORTED_CATEGORIES
            ]
        },
        index=SUPPORTED_CATEGORIES,
    )
    st.bar_chart(chart_data, color="#38BDF8")

    st.subheader("Recent achievements")
    recent_rows = [
        {
            "Reg Number": record.get("student_id"),
            "Student Name": record.get("student_name") or "—",
            "Category": record.get("predicted_category"),
            "Title": record.get("title"),
            "Created": record.get("created_at"),
        }
        for record in records[:8]
    ]
    st.dataframe(pd.DataFrame(recent_rows), hide_index=True, width="stretch")


render()
