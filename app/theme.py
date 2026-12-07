"""Shared visual theme, CSS styling, and subtle UI polish helpers."""

import streamlit as st

CUSTOM_CSS = """
<style>
/* Hide Streamlit's built-in Deploy button in local/demo mode */
[data-testid="stAppDeployButton"] {
    display: none !important;
}

/* Subtle ambient backdrop */
[data-testid="stAppViewContainer"] {
    background-image:
        radial-gradient(circle at 18% 0%, rgba(56, 189, 248, 0.08), transparent 42%),
        radial-gradient(circle at 86% 8%, rgba(99, 102, 241, 0.09), transparent 38%);
}

/* Main container spacing */
[data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Polished page titles with subtle accent bar */
h1 {
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    padding-bottom: 0.45rem;
    margin-bottom: 0.4rem !important;
    border-bottom: 2px solid rgba(56, 189, 248, 0.28);
}

h2, h3 {
    letter-spacing: -0.01em;
    color: #E2E8F0 !important;
}

/* Elevated KPI metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(19, 28, 49, 0.92), rgba(15, 23, 42, 0.96));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
    transition: border-color 0.2s ease, transform 0.2s ease;
}

[data-testid="stMetric"]:hover {
    border-color: rgba(56, 189, 248, 0.48);
    transform: translateY(-1px);
}

[data-testid="stMetricLabel"] {
    font-size: 0.85rem !important;
    color: #94A3B8 !important;
    font-weight: 500 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #0B1120 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}

[data-testid="stSidebarNav"] a {
    border-radius: 10px;
    margin: 2px 6px;
    transition: background-color 0.15s ease;
}

/* Primary action buttons */
button[kind="primary"] {
    background: linear-gradient(135deg, #0284C7 0%, #4F46E5 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.25rem !important;
    box-shadow: 0 6px 18px rgba(56, 189, 248, 0.22);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 24px rgba(56, 189, 248, 0.32);
}

/* Rounded containers, expanders, dataframes, and inputs */
[data-testid="stExpander"] {
    background: rgba(19, 28, 49, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 12px !important;
    overflow: hidden;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    overflow: hidden;
}

[data-baseweb="select"] > div,
textarea,
input {
    border-radius: 10px !important;
}

/* Brand badge in sidebar */
.brand-card {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(99, 102, 241, 0.16));
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-bottom: 1rem;
}
.brand-card-title {
    font-size: 1rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.2rem;
}
.brand-card-sub {
    font-size: 0.78rem;
    color: #94A3B8;
}

/* Inline XAI token attribution box */
.xai-text-box {
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    line-height: 2.0;
    font-size: 0.98rem;
    color: #E2E8F0;
    white-space: pre-wrap;
}
.xai-tok-pos {
    border-radius: 6px;
    padding: 2px 6px;
    font-weight: 600;
    border-bottom: 2px solid #22C55E;
    color: #ECFDF5;
}
.xai-tok-neg {
    border-radius: 6px;
    padding: 2px 6px;
    font-weight: 600;
    border-bottom: 2px solid #F97316;
    color: #FFF7ED;
}
</style>
"""


def render_xai_highlighted_text(token_highlights: list[dict[str, object]]) -> None:
    """Render original text with green/orange attribution highlights for XAI."""
    import html

    if not token_highlights:
        return

    max_abs = max(
        (abs(float(item.get("weight", 0.0))) for item in token_highlights),
        default=0.0,
    )
    parts: list[str] = []
    for item in token_highlights:
        token = str(item.get("token", ""))
        weight = float(item.get("weight", 0.0))
        escaped = html.escape(token)
        if max_abs > 0 and weight > 0.0005:
            alpha = 0.18 + 0.42 * min(1.0, abs(weight) / max_abs)
            parts.append(
                f'<span class="xai-tok-pos" style="background:rgba(34,197,94,{alpha:.2f});" '
                f'title="Supports prediction: +{weight:.4f}">{escaped}</span>'
            )
        elif max_abs > 0 and weight < -0.0005:
            alpha = 0.16 + 0.38 * min(1.0, abs(weight) / max_abs)
            parts.append(
                f'<span class="xai-tok-neg" style="background:rgba(249,115,22,{alpha:.2f});" '
                f'title="Opposes prediction: {weight:.4f}">{escaped}</span>'
            )
        else:
            parts.append(escaped)

    st.markdown(f'<div class="xai-text-box">{"".join(parts)}</div>', unsafe_allow_html=True)
    st.caption(
        "🟢 Green = words pushing **toward** the predicted category · "
        "🟠 Orange = words pulling **away** toward competing categories (hover any highlighted word for exact weight)."
    )


def apply_custom_theme() -> None:
    """Inject consistent modern CSS styling for the active Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render a compact branded header in the sidebar."""
    st.sidebar.markdown(
        """
        <div class="brand-card">
            <div class="brand-card-title">🎓 Achievement Intelligence</div>
            <div class="brand-card-sub">Team 8 · Supervised ML &amp; XAI Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
