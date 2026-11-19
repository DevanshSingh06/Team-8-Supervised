"""Home dashboard page."""

import streamlit as st

from app.api_client import check_backend_health


def render() -> None:
    """Display backend availability and explain which metrics are not ready."""
    st.title("Student Achievement Dashboard")
    st.caption("A central view of submitted student achievements.")

    api_online, api_message = check_backend_health()
    status_column, achievements_column = st.columns(2)
    with status_column:
        st.metric("Backend status", "Online" if api_online else "Offline")
        if api_online:
            st.success(api_message)
        else:
            st.warning(api_message)
    with achievements_column:
        st.metric("Achievements recorded", "Unavailable")
        st.caption("The backend does not yet provide an achievements listing endpoint.")

    st.subheader("Achievement activity")
    st.info(
        "Charts and recent activity will appear when the backend exposes achievement "
        "history data. No sample statistics are shown."
    )


render()
