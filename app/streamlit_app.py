"""Streamlit application entry point and navigation."""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))

import streamlit as st

from app.api_client import get_api_base_url
from app.theme import apply_custom_theme, render_sidebar_brand


def run() -> None:
    """Configure and run the multi-page application."""
    st.set_page_config(
        page_title="Student Achievement Intelligence",
        page_icon="🎓",
        layout="wide",
    )
    apply_custom_theme()
    render_sidebar_brand()
    st.sidebar.text_input(
        "FastAPI backend URL",
        value=get_api_base_url(),
        key="backend_url",
        help="Override the BACKEND_URL environment variable for this session.",
    )
    st.sidebar.caption(
        "Tip: Use the searchable dropdowns on Upload, Achievement History, and "
        "Student Profile (type `12` for registration numbers)."
    )
    navigation = st.navigation(
        [
            st.Page(str(APP_DIR / "pages" / "dashboard.py"), title="Dashboard", icon="📊", default=True),
            st.Page(str(APP_DIR / "pages" / "upload.py"), title="Upload Achievement", icon="📄"),
            st.Page(str(APP_DIR / "pages" / "ai_insights.py"), title="AI Intelligence & XAI", icon="🤖"),
            st.Page(str(APP_DIR / "pages" / "achievements.py"), title="Achievement History", icon="🏆"),
            st.Page(str(APP_DIR / "pages" / "profile.py"), title="Student Profile", icon="👤"),
        ]
    )
    navigation.run()


if __name__ == "__main__":
    run()
