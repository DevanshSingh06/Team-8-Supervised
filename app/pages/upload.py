"""Achievement submission form and real backend result display."""

import pandas as pd
import streamlit as st

from app.api_client import (
    BackendAPIError,
    get_api_base_url,
    submit_achievement,
)
from app.catalog import load_achievement_presets, load_student_directory
from app.theme import apply_custom_theme, render_xai_highlighted_text

OTHER_ACHIEVEMENT_OPTION = "Other (enter custom achievement)"

METADATA_FIELDS = (
    ("title", "Title"),
    ("event_name", "Event"),
    ("organization", "Organization"),
    ("achievement_date", "Date"),
    ("award_or_rank", "Award or rank"),
)


def _show_result(result: dict[str, object]) -> None:
    st.subheader("Classification result")
    confidence = float(result["confidence"])
    result_column, confidence_column = st.columns(2)
    result_column.metric("Predicted category", str(result["predicted_category"]))
    confidence_column.metric(
        "Prediction confidence",
        f"{confidence:.1%}",
        help=f"Decimal confidence: {confidence:.4f}",
    )

    student_name = result.get("student_name")
    student_id = result.get("student_id")
    if student_name:
        st.caption(f"Student: **{student_name}** (`{student_id}`)")

    st.subheader("Extracted information")
    metadata_columns = st.columns(len(METADATA_FIELDS))
    for column, (key, label) in zip(metadata_columns, METADATA_FIELDS):
        value = result.get(key)
        column.write(f"**{label}**")
        column.write(str(value) if value else "Not extracted")

    if result.get("is_duplicate") is True:
        duplicate_id = result.get("duplicate_of_id")
        if duplicate_id is None:
            st.warning("Possible duplicate detected; the matching record ID was not provided.")
        else:
            st.warning(f"Possible duplicate detected. It matches achievement ID {duplicate_id}.")

    status = result.get("verification_status", "unknown")
    st.warning(
        f"Verification status: **{status}**. Text extraction and OCR do not verify "
        "document or achievement authenticity."
    )

    probabilities = result.get("category_probabilities")
    explanations = result.get("ai_explanation")
    token_highlights = result.get("token_highlights")
    if (
        isinstance(probabilities, list) and probabilities
        or isinstance(explanations, list) and explanations
        or isinstance(token_highlights, list) and token_highlights
    ):
        st.subheader("Explainable AI (Why this category was chosen)")
        if isinstance(token_highlights, list) and token_highlights:
            render_xai_highlighted_text(token_highlights)
        prob_col, xai_col = st.columns(2)
        if isinstance(probabilities, list) and probabilities:
            with prob_col:
                st.caption("Top predicted category probabilities")
                prob_rows = [
                    {
                        "Category": item["category"],
                        "Probability": round(float(item["probability"]) * 100, 2),
                    }
                    for item in probabilities[:5]
                ]
                st.bar_chart(pd.DataFrame(prob_rows).set_index("Category"), color="#38BDF8")
        if isinstance(explanations, list) and explanations:
            with xai_col:
                st.caption("Top domain keywords / n-grams influencing the prediction")
                feat_rows = [
                    {
                        "Keyword / Phrase": item["feature"],
                        "AI Weight": round(float(item["contribution"]), 4),
                    }
                    for item in explanations
                ]
                st.dataframe(pd.DataFrame(feat_rows), hide_index=True, width="stretch")


def render() -> None:
    """Submit text and/or a supported document to the FastAPI backend."""
    apply_custom_theme()
    st.title("Upload an Achievement")
    st.caption(
        "Start typing `12` to search pre-loaded registration numbers, pick a student name "
        "and achievement template, or enter your own details."
    )

    base_url = get_api_base_url(st.session_state.get("backend_url"))
    directory = load_student_directory(base_url)
    presets = load_achievement_presets(base_url)
    preset_by_label = {preset.label: preset.raw_text for preset in presets}
    preset_labels = list(preset_by_label.keys())

    id_col, name_col = st.columns(2)
    with id_col:
        student_id = st.selectbox(
            "Registration Number (Student ID) *",
            options=directory.reg_numbers,
            index=None,
            format_func=lambda reg: (
                f"{reg} — {directory.reg_to_name[reg]}"
                if reg in directory.reg_to_name
                else str(reg)
            ),
            placeholder="Type 12... to search or enter a new reg number",
            accept_new_options=True,
            filter_mode="contains",
            key="upload_reg_number",
        )

    if student_id != st.session_state.get("_last_upload_reg_number"):
        st.session_state["_last_upload_reg_number"] = student_id
        if isinstance(student_id, str) and student_id in directory.reg_to_name:
            st.session_state["upload_student_name"] = directory.reg_to_name[student_id]

    with name_col:
        student_name = st.selectbox(
            "Student Name",
            options=directory.student_names,
            index=None,
            placeholder="Search or enter student name",
            accept_new_options=True,
            filter_mode="contains",
            key="upload_student_name",
        )

    selected_preset = st.selectbox(
        "Achievement (pick a pre-loaded achievement or 'Other')",
        options=[OTHER_ACHIEVEMENT_OPTION, *preset_labels],
        index=None,
        placeholder="Type keywords to search, or choose 'Other (enter custom achievement)'",
        accept_new_options=True,
        filter_mode="contains",
        key="upload_achievement_preset",
    )

    if selected_preset != st.session_state.get("_last_upload_preset"):
        st.session_state["_last_upload_preset"] = selected_preset
        if selected_preset == OTHER_ACHIEVEMENT_OPTION:
            st.session_state["upload_achievement_text"] = ""
        elif isinstance(selected_preset, str) and selected_preset.strip():
            st.session_state["upload_achievement_text"] = preset_by_label.get(
                selected_preset,
                selected_preset,
            )

    custom_title = ""
    if selected_preset == OTHER_ACHIEVEMENT_OPTION:
        custom_title = st.text_input(
            "Custom achievement title (optional)",
            placeholder="e.g., Smart Campus Energy Monitor",
            key="upload_custom_title",
        )

    text = st.text_area(
        "Custom achievement description"
        if selected_preset == OTHER_ACHIEVEMENT_OPTION
        else "Achievement description",
        height=150,
        key="upload_achievement_text",
        placeholder=(
            "Write your own achievement description here (event, date, award, organization)..."
            if selected_preset == OTHER_ACHIEVEMENT_OPTION
            else "Describe the achievement or select a pre-loaded achievement above..."
        ),
    )
    uploaded_file = st.file_uploader(
        "PDF or image document",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=False,
    )
    submitted = st.button("Submit achievement", type="primary")

    if not submitted:
        return

    normalized_student_id = student_id.strip() if isinstance(student_id, str) else ""
    normalized_student_name = student_name.strip() if isinstance(student_name, str) else ""
    normalized_text = text.strip() if isinstance(text, str) else ""
    normalized_custom_title = custom_title.strip() if isinstance(custom_title, str) else ""
    if normalized_custom_title and normalized_text and not normalized_text.lower().startswith("title:"):
        normalized_text = f"Title: {normalized_custom_title}\n{normalized_text}"

    if not normalized_student_id:
        st.error("Select or enter a registration number (Student ID).")
        return
    if not normalized_text and uploaded_file is None:
        st.error("Select or enter an achievement description, or choose a file.")
        return

    try:
        result = submit_achievement(
            student_id=normalized_student_id,
            student_name=normalized_student_name or None,
            text=normalized_text,
            uploaded_file=uploaded_file,
            base_url=base_url,
        )
    except ValueError as error:
        st.error(str(error))
        return
    except BackendAPIError as error:
        if error.status_code in {400, 422}:
            st.error(f"The submission was rejected: {error.detail}")
        elif error.status_code == 503:
            st.error(
                f"The document could not be processed: {error.detail} "
                "For image OCR, confirm that Tesseract is installed on the backend."
            )
        elif error.status_code is None:
            st.error(
                f"The backend is unavailable. Check that it is running at the selected "
                f"URL. Details: {error.detail}"
            )
        else:
            st.error(f"The backend could not process the submission: {error.detail}")
        return

    st.success("Achievement submitted and saved.")
    _show_result(result)


render()
