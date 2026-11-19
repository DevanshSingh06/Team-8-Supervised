"""Achievement submission form and real backend result display."""

import streamlit as st

from app.api_client import (
    BackendAPIError,
    get_api_base_url,
    submit_achievement,
)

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


def render() -> None:
    """Submit text and/or a supported document to the FastAPI backend."""
    st.title("Upload an Achievement")
    st.caption("Submit a description, a document, or both for classification.")

    with st.form("achievement_submission"):
        student_id = st.text_input("Student ID *")
        text = st.text_area("Achievement description", height=150)
        uploaded_file = st.file_uploader(
            "PDF or image document",
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=False,
        )
        submitted = st.form_submit_button("Submit achievement")

    if not submitted:
        return
    if not student_id.strip():
        st.error("Enter a student ID.")
        return
    if not text.strip() and uploaded_file is None:
        st.error("Enter an achievement description or choose a file.")
        return

    try:
        result = submit_achievement(
            student_id=student_id,
            text=text,
            uploaded_file=uploaded_file,
            base_url=get_api_base_url(st.session_state.get("backend_url")),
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
