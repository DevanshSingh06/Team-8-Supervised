"""Interactive AI explainability, similarity search, and model benchmark page."""

import pandas as pd
import streamlit as st

from app.api_client import (
    BackendAPIError,
    analyze_achievement_with_ai,
    fetch_ai_model_info,
    get_api_base_url,
)
from app.catalog import load_achievement_presets
from app.theme import apply_custom_theme, render_xai_highlighted_text

OTHER_ANALYZE_OPTION = "Custom text (write your own)"


def _render_model_overview(base_url: str) -> None:
    st.subheader("Model Architecture & Benchmark")
    try:
        info = fetch_ai_model_info(base_url)
    except BackendAPIError as error:
        st.info(f"Model evaluation details unavailable while backend is offline: {error.detail}")
        return

    selected_model = str(info["selected_model"])
    models = info.get("models", {})
    selected_metrics = models.get(selected_model, {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Classifier", selected_model.replace("_", " ").title())
    m2.metric("Test Accuracy", f"{float(selected_metrics.get('accuracy', 0.0)):.1%}")
    m3.metric("Weighted F1", f"{float(selected_metrics.get('weighted_f1', 0.0)):.4f}")
    m4.metric("Training Dataset", f"{info.get('dataset_rows', 0)} rows")

    comparison_rows = []
    for name, metrics in models.items():
        if not isinstance(metrics, dict):
            continue
        comparison_rows.append(
            {
                "Model": name,
                "Selected": "Yes" if name == selected_model else "No",
                "Accuracy": f"{float(metrics.get('accuracy', 0.0)):.2%}",
                "Weighted Precision": f"{float(metrics.get('weighted_precision', 0.0)):.4f}",
                "Weighted Recall": f"{float(metrics.get('weighted_recall', 0.0)):.4f}",
                "Weighted F1": f"{float(metrics.get('weighted_f1', 0.0)):.4f}",
            }
        )
    if comparison_rows:
        st.dataframe(pd.DataFrame(comparison_rows), hide_index=True, width="stretch")

    report = selected_metrics.get("classification_report", {})
    if isinstance(report, dict):
        per_class_rows = [
            {
                "Category": label,
                "Precision": round(float(values.get("precision", 0.0)), 3),
                "Recall": round(float(values.get("recall", 0.0)), 3),
                "F1-Score": round(float(values.get("f1-score", 0.0)), 3),
                "Test Support": int(values.get("support", 0)),
            }
            for label, values in report.items()
            if isinstance(values, dict)
            and label not in {"accuracy", "macro avg", "weighted avg"}
        ]
        if per_class_rows:
            with st.expander("Per-category held-out evaluation metrics"):
                st.dataframe(pd.DataFrame(per_class_rows), hide_index=True, width="stretch")

    if info.get("dataset_note"):
        st.caption(f"Note: {info['dataset_note']}")


def _render_xai_section(analysis: dict[str, object]) -> None:
    st.subheader("Explainable AI (XAI) — How & Why the Model Decided")
    predicted = str(analysis["predicted_category"])
    confidence = float(analysis["confidence"])

    token_highlights = analysis.get("token_highlights", [])
    if isinstance(token_highlights, list) and token_highlights:
        st.markdown("**1. Evidence Highlighted Directly in Your Input Text**")
        render_xai_highlighted_text(token_highlights)

    # 2. Supporting vs Opposing Contributions + Linear Math
    st.markdown("**2. Feature Attribution Breakdown (Stop-Words Removed)**")
    supporting = analysis.get("supporting_features", [])
    opposing = analysis.get("opposing_features", [])
    math_info = analysis.get("decision_math")

    if isinstance(math_info, dict):
        d1, d2, d3 = st.columns(3)
        d1.metric("Base Class Bias (Intercept)", f"{float(math_info['intercept']):+.4f}")
        d2.metric("Sum of Word Weights", f"{float(math_info['feature_sum']):+.4f}")
        d3.metric(
            "Final Linear Decision Score",
            f"{float(math_info['decision_score']):+.4f}",
            help="Decision Score = Intercept + Sum(TF-IDF x Classifier Weight)",
        )

    sup_col, opp_col = st.columns(2)
    with sup_col:
        st.caption(f"Top evidence **supporting** `{predicted}` (+)")
        if isinstance(supporting, list) and supporting:
            sup_df = pd.DataFrame(
                [
                    {
                        "Word / N-gram": item["feature"],
                        "Weight (+)": round(float(item["contribution"]), 4),
                    }
                    for item in supporting
                ]
            )
            st.dataframe(sup_df, hide_index=True, width="stretch")
        else:
            st.info("No positive supporting terms found.")

    with opp_col:
        st.caption(f"Top evidence **opposing** `{predicted}` (−)")
        if isinstance(opposing, list) and opposing:
            opp_df = pd.DataFrame(
                [
                    {
                        "Word / N-gram": item["feature"],
                        "Weight (−)": round(float(item["contribution"]), 4),
                    }
                    for item in opposing
                ]
            )
            st.dataframe(opp_df, hide_index=True, width="stretch")
        else:
            st.info("No strong opposing terms found in this text.")

    # 3. Contrastive XAI: Why Predicted vs Runner-Up
    contrastive = analysis.get("contrastive")
    if isinstance(contrastive, dict):
        runner_up = str(contrastive["runner_up_category"])
        runner_prob = float(contrastive["runner_up_probability"])
        st.markdown(
            f"**3. Contrastive XAI: Why `{predicted}` ({confidence:.1%}) instead of `{runner_up}` ({runner_prob:.1%})?**"
        )
        c_left, c_right = st.columns(2)
        fav_pred = contrastive.get("favoring_predicted", [])
        fav_run = contrastive.get("favoring_runner_up", [])
        with c_left:
            st.caption(f"Words favoring **`{predicted}`** over `{runner_up}`")
            if isinstance(fav_pred, list) and fav_pred:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Feature": x["feature"], "Margin Δ": f"{float(x['contribution']):+.4f}"}
                            for x in fav_pred
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.info("No terms favored the winner over runner-up.")
        with c_right:
            st.caption(f"Words favoring **`{runner_up}`** over `{predicted}`")
            if isinstance(fav_run, list) and fav_run:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Feature": x["feature"], "Margin Δ": f"{float(x['contribution']):+.4f}"}
                            for x in fav_run
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.info(f"No terms favored `{runner_up}` over `{predicted}`.")

    # 4. Counterfactual Faithfulness Proof
    counterfactual = analysis.get("counterfactual")
    if isinstance(counterfactual, dict) and counterfactual.get("masked_words"):
        masked_words = counterfactual["masked_words"]
        orig_prob = float(counterfactual["original_probability"])
        pert_prob = float(counterfactual["perturbed_probability"])
        drop = float(counterfactual["probability_drop"])
        pert_cat = str(counterfactual["perturbed_category"])
        pert_conf = float(counterfactual["perturbed_confidence"])

        st.markdown("**4. Live Counterfactual Proof (Do Those Words Actually Cause the Prediction?)**")
        p1, p2, p3 = st.columns(3)
        p1.metric("Original Prediction", f"{predicted} ({orig_prob:.1%})")
        p2.metric(
            f"`{predicted}` After Masking Top Words",
            f"{pert_prob:.1%}",
            delta=f"{-drop:.1%}",
        )
        p3.metric("New Prediction Without Those Words", f"{pert_cat} ({pert_conf:.1%})")

        st.caption(
            f"Masked top keywords `{', '.join(masked_words)}` → `{predicted}` confidence changed by "
            f"**{-drop:+.1%}**."
        )
        with st.expander("View masked text used for counterfactual test"):
            st.code(str(counterfactual["masked_text"]), language="text")


def render() -> None:
    """Showcase how AI powers classification, explainability, extraction, and similarity."""
    apply_custom_theme()
    st.title("AI Intelligence & Explainability")
    st.caption(
        "Inspect live supervised ML predictions, probability scores across all 10 categories, "
        "token-highlighted Explainable AI (XAI), contrastive reasoning, counterfactual faithfulness, "
        "and TF-IDF similarity matching."
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.info("**1. Supervised ML Classifier**\n\nStop-word-filtered TF-IDF (1-2 n-grams) + Calibrated LinearSVC / Logistic Regression.")
    p2.info("**2. Token & Contrastive XAI**\n\nHighlights exact causal words, positive/negative weights, and runner-up class contrasts.")
    p3.info("**3. Counterfactual Proof**\n\nMasks top XAI words live to prove how much the model's prediction drops without them.")
    p4.info("**4. Similarity & Extraction**\n\nTF-IDF cosine similarity flags duplicates (>= 85%); regex pulls event, org, date & award.")

    base_url = get_api_base_url(st.session_state.get("backend_url"))
    st.subheader("Live AI Achievement Analyzer")

    presets = load_achievement_presets(base_url)
    preset_by_label = {preset.label: preset.raw_text for preset in presets}
    selected_preset = st.selectbox(
        "Load a sample or stored achievement to inspect with AI",
        options=[OTHER_ANALYZE_OPTION, *preset_by_label.keys()],
        index=1 if preset_by_label else 0,
        filter_mode="contains",
        key="ai_analyzer_preset",
    )

    if selected_preset != st.session_state.get("_last_ai_preset"):
        st.session_state["_last_ai_preset"] = selected_preset
        st.session_state.pop("last_ai_analysis_result", None)
        if selected_preset == OTHER_ANALYZE_OPTION:
            st.session_state["ai_analyzer_text"] = ""
        elif isinstance(selected_preset, str) and selected_preset in preset_by_label:
            st.session_state["ai_analyzer_text"] = preset_by_label[selected_preset]

    analysis_text = st.text_area(
        "Achievement text to analyze",
        height=130,
        key="ai_analyzer_text",
        placeholder="Paste or type any achievement description to see live AI reasoning...",
    )

    analyze_clicked = st.button("Analyze with AI", type="primary")
    auto_run = bool(
        isinstance(analysis_text, str)
        and analysis_text.strip()
        and "last_ai_analysis_result" not in st.session_state
    )

    if analyze_clicked or auto_run:
        cleaned = analysis_text.strip() if isinstance(analysis_text, str) else ""
        if not cleaned:
            if analyze_clicked:
                st.error("Enter achievement text to analyze.")
        else:
            try:
                st.session_state["last_ai_analysis_result"] = analyze_achievement_with_ai(
                    cleaned,
                    base_url=base_url,
                )
            except (ValueError, BackendAPIError) as error:
                if analyze_clicked:
                    st.error(f"Could not run AI analysis: {error}")

    analysis = st.session_state.get("last_ai_analysis_result")
    if isinstance(analysis, dict):
        c1, c2, c3 = st.columns(3)
        c1.metric("AI Predicted Category", str(analysis["predicted_category"]))
        c2.metric("Confidence Score", f"{float(analysis['confidence']):.1%}")
        c3.metric("XAI Method", str(analysis.get("explanation_method", "tfidf_linear_weights")))

        st.markdown("**All 10 Category Probabilities**")
        prob_rows = [
            {
                "Category": item["category"],
                "Probability (%)": round(float(item["probability"]) * 100, 2),
            }
            for item in analysis.get("category_probabilities", [])
        ]
        if prob_rows:
            st.bar_chart(pd.DataFrame(prob_rows).set_index("Category"), color="#38BDF8")

        st.divider()
        _render_xai_section(analysis)
        st.divider()

        extracted = analysis.get("extracted_information", {})
        if isinstance(extracted, dict):
            st.markdown("**Extracted Structured Metadata**")
            meta_cols = st.columns(5)
            labels = (
                ("title", "Title"),
                ("event_name", "Event"),
                ("organization", "Organization"),
                ("achievement_date", "Date"),
                ("award_or_rank", "Award / Rank"),
            )
            for col, (key, title) in zip(meta_cols, labels):
                col.write(f"**{title}**")
                col.write(str(extracted.get(key) or "Not extracted"))

        similar = analysis.get("similar_achievements", [])
        st.markdown("**TF-IDF Cosine Similarity Scan (Against Stored Database Records)**")
        if similar:
            sim_rows = [
                {
                    "ID": item["achievement_id"],
                    "Reg Number": item["student_id"],
                    "Student Name": item.get("student_name") or "—",
                    "Title": item.get("title") or "—",
                    "Category": item.get("predicted_category") or "—",
                    "Similarity": f"{float(item['similarity']):.1%}",
                    "Duplicate Flag (>=85%)": "Possible Duplicate" if float(item["similarity"]) >= 0.85 else "Distinct",
                }
                for item in similar
            ]
            st.dataframe(pd.DataFrame(sim_rows), hide_index=True, width="stretch")
        else:
            st.info("No similar stored records found.")

    st.divider()
    _render_model_overview(base_url)


render()
