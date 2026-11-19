"""Streamlit application entry point and navigation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app.api_client import get_api_base_url


def run() -> None:
    """Configure and run the multi-page application."""
    st.set_page_config(
        page_title="Student Achievement Intelligence",
        page_icon="🎓",
        layout="wide",
    )
    st.sidebar.text_input(
        "FastAPI backend URL",
        value=get_api_base_url(),
        key="backend_url",
        help="Override the BACKEND_URL environment variable for this session.",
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
