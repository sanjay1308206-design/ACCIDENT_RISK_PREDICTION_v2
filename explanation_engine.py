# src/explainability/explanation_engine.py

import numpy as np
import streamlit as st


def format_feature_name(name: str) -> str:
    """
    Convert snake_case feature names into clean, human-readable labels.
    Example: "speed_limit_kmh" -> "Speed Limit"
    """
    if not name:
        return ""
    return " ".join(word.capitalize() for word in name.split("_") if word.lower() not in ["kmh", "km"])


def _extract_top_features(shap_values_dict, top_n=5):
    """
    Sort features by absolute SHAP value and return top N.
    """
    if not shap_values_dict:
        return []

    sorted_items = sorted(
        shap_values_dict.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )
    return sorted_items[:top_n]


def _separate_factors(top_features):
    """
    Split features into positive (risk increasing) and negative (risk reducing).
    """
    positive = [(k, v) for k, v in top_features if v > 0]
    negative = [(k, v) for k, v in top_features if v < 0]
    return positive, negative


def get_ai_explanation(prediction_label, confidence, shap_values_dict, context=None):
    """
    Generate human-readable explanation using SHAP values only.
    """

    if not shap_values_dict:
        return "No explanation available due to missing feature contributions."

    top_features = _extract_top_features(shap_values_dict, top_n=5)
    positive, negative = _separate_factors(top_features)

    pos_features_text = ", ".join(format_feature_name(f[0]) for f in positive)
    neg_features_text = ", ".join(format_feature_name(f[0]) for f in negative)

    confidence_pct = round(confidence , 1)

    # LOW RISK
    if prediction_label.upper() == "LOW":
        explanation = (
            f"The model predicts a LOW accident risk with {confidence_pct}% confidence. "
        )

        if negative:
            explanation += (
                f"This is mainly due to favorable conditions such as {neg_features_text}, "
                f"which significantly reduce the likelihood of an accident. "
            )

        if positive:
            explanation += (
                f"Although there are minor risk factors like {pos_features_text}, "
                f"their overall impact is limited."
            )

        explanation += " Overall, the situation appears relatively safe."

    # HIGH RISK
    elif prediction_label.upper() == "HIGH":
        explanation = (
            f"The model predicts a HIGH accident risk with {confidence_pct}% confidence. "
        )

        if positive:
            explanation += (
                f"The primary contributors to this elevated risk include {pos_features_text}, "
                f"which strongly increase accident probability. "
            )

        if negative:
            explanation += (
                f"Some mitigating factors such as {neg_features_text} are present, "
                f"but they are not sufficient to offset the overall risk."
            )

        explanation += " Immediate caution is strongly advised."

    # MEDIUM RISK
    else:
        explanation = (
            f"The model predicts a MEDIUM accident risk with {confidence_pct}% confidence. "
        )

        if positive:
            explanation += (
                f"Risk-increasing factors like {pos_features_text} are contributing to potential danger, "
            )

        if negative:
            explanation += (
                f"while mitigating elements such as {neg_features_text} help reduce overall risk. "
            )

        explanation += (
            "The situation is balanced between safe and risky conditions, requiring moderate caution."
        )

    return explanation


def render_explanation_card(
    explanation,
    prediction_label,
    confidence,
    shap_values_dict,
    show_feature_bars=True
):
    """
    Render explanation UI in Streamlit.
    """

    label = prediction_label.upper()
    confidence_pct = round(confidence * 100, 1)

    # Color mapping
    color_map = {
        "LOW": "#16a34a",     # green
        "MEDIUM": "#f59e0b",  # yellow
        "HIGH": "#dc2626"     # red
    }
    label_color = color_map.get(label, "#6b7280")

    # Header Card
    st.markdown(
        f"""
        <div style="
            padding: 16px;
            border-radius: 12px;
            background-color: #111827;
            border: 1px solid #374151;
        ">
            <h3 style="color:{label_color}; margin-bottom: 8px;">
                Risk Level: {label}
            </h3>
            <p style="color: #d1d5db; margin: 0;">
                Confidence: {confidence_pct}%
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Explanation")
    st.write(explanation)

    if not show_feature_bars or not shap_values_dict:
        return

    st.markdown("### Key Contributing Factors")

    top_features = _extract_top_features(shap_values_dict, top_n=5)

    feature_names = [format_feature_name(k) for k, _ in top_features]
    values = [v for _, v in top_features]

    # Normalize values for display
    max_val = max(abs(v) for v in values) if values else 1
    normalized = [v / max_val for v in values]

    for name, val, norm in zip(feature_names, values, normalized):
        color = "#dc2626" if val > 0 else "#16a34a"  # red or green
        width = int(abs(norm) * 100)

        st.markdown(
            f"""
            <div style="margin-bottom: 8px;">
                <div style="font-size: 14px; color: #e5e7eb;">{name}</div>
                <div style="
                    height: 10px;
                    background-color: #1f2937;
                    border-radius: 6px;
                    overflow: hidden;
                ">
                    <div style="
                        width: {width}%;
                        height: 100%;
                        background-color: {color};
                    "></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )