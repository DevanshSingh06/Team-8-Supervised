"""Streamlit application entry point and navigation."""

import streamlit as st


def run() -> None:
    """Configure and run the multi-page application."""
    st.set_page_config(
        page_title="Student Achievement Intelligence",
        page_icon="🎓",
        layout="wide",
    )
    navigation = st.navigation(
        [
            st.Page("pages/dashboard.py", title="Dashboard", icon="📊", default=True),
            st.Page("pages/upload.py", title="Upload Achievement", icon="📄"),
            st.Page("pages/achievements.py", title="Achievement History", icon="🏆"),
            st.Page("pages/profile.py", title="Student Profile", icon="👤"),
        ]
    )
    navigation.run()


if __name__ == "__main__":
    run()
