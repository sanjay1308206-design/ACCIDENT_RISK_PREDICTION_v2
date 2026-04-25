"""
src/explainability/shap_explainer.py
SHAP-based explainability layer.
Provides:
  - Feature contribution scores per prediction
  - Human-readable explanation sentences
  - What-if scenario comparison
"""

import os, sys, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import joblib
from typing import Dict, List, Tuple, Optional, Any

from config.settings import SHAP_EXPLAINER, FEATURES_PATH

logger = logging.getLogger("shap_explainer")


# ── Feature descriptions (human-readable names for each feature) ───────────────
FEATURE_DESCRIPTIONS = {
    "latitude":           "location latitude",
    "longitude":          "location longitude",
    "hour":               "hour of day",
    "is_night":           "nighttime driving (22:00–05:00)",
    "is_evening":         "evening hours (18:00–21:00)",
    "is_rush":            "rush hour (07–09 or 17–19)",
    "hour_bucket":        "time of day period",
    "day_enc":            "day of week",
    "is_weekend":         "weekend travel",
    "weather_enc":        "weather severity",
    "is_rainy":           "rain or snow",
    "is_foggy":           "foggy conditions",
    "is_bad_weather":     "adverse weather",
    "road_enc":           "road type risk level",
    "is_highway":         "highway driving",
    "density_enc":        "traffic density",
    "visibility_enc":     "visibility level",
    "is_low_visibility":  "low visibility conditions",
    "speed_limit_norm":   "speed limit",
    "is_high_speed":      "high-speed road (≥80 km/h)",
    "vehicle_count_norm": "vehicle count on road",
    "is_crowded":         "crowded road conditions",
    "city_risk":          "city accident rate index",
    "geo_risk_score":     "geo-spatial risk (historical accidents nearby)",
    "night_bad_weather":  "nighttime + bad weather combination",
    "highway_high_speed": "highway + high speed combination",
    "weather_vis_hazard": "bad weather + low visibility combination",
    "night_crowded":      "night + high traffic combination",
    "speed_weather_risk": "speed × weather severity interaction",
}

# Risk contribution thresholds for explanation sentences
HIGH_CONTRIB_THRESHOLD = 0.08
MED_CONTRIB_THRESHOLD  = 0.04


class SHAPExplainer:
    """Wraps a saved SHAP TreeExplainer and generates human-readable output."""

    def __init__(self):
        self._explainer  = None
        self._feat_cols  = None
        self._loaded     = False

    def load(self):
        if not os.path.exists(SHAP_EXPLAINER):
            logger.warning("[SHAP] No saved explainer found. Run train.py first.")
            return self
        self._explainer = joblib.load(SHAP_EXPLAINER)
        self._feat_cols = joblib.load(FEATURES_PATH)
        self._loaded    = True
        logger.info("[SHAP] Explainer loaded.")
        return self

    # ── Core: compute SHAP values for one row ──────────────────────────────────
    def explain_row(
        self,
        feature_vector: np.ndarray,
        predicted_class_idx: int,
        label_classes: List[str],
    ) -> Dict[str, Any]:
        """
        Returns:
          contributions  : {feature_name: shap_value} for predicted class
          top_factors    : sorted list of (feature_name, value, contribution)
          explanation    : human-readable string
          waterfall_data : list of dicts for chart rendering
        """
        if not self._loaded or self._explainer is None:
            return self._fallback_explanation()

        try:
            shap_vals = self._explainer.shap_values(feature_vector.reshape(1, -1))

            # Handle both SHAP output formats:
            #   Old format (list): shap_vals[class_idx][sample_idx, :]
            #   New format (3D ndarray): shap_vals[sample_idx, :, class_idx]
            if isinstance(shap_vals, list):
                class_shap = np.array(shap_vals[predicted_class_idx][0])
            else:
                # shap_vals shape: (n_samples, n_features, n_classes)
                class_shap = shap_vals[0, :, predicted_class_idx]

            feat_names = self._feat_cols

            # Build contribution dict
            contributions = {
                feat_names[i]: round(float(class_shap[i]), 5)
                for i in range(len(feat_names))
            }

            # Sort by absolute contribution
            sorted_contribs = sorted(
                contributions.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )

            # Top 8 factors for display
            top_factors = []
            for feat, contrib in sorted_contribs[:8]:
                feat_val = float(feature_vector[feat_names.index(feat)])
                top_factors.append({
                    "feature":     feat,
                    "description": FEATURE_DESCRIPTIONS.get(feat, feat),
                    "value":       round(feat_val, 4),
                    "shap":        round(contrib, 5),
                    "direction":   "↑ increases risk" if contrib > 0 else "↓ reduces risk",
                })

            explanation = self._build_explanation(
                top_factors, label_classes[predicted_class_idx]
            )

            waterfall = [
                {
                    "feature":  FEATURE_DESCRIPTIONS.get(f["feature"], f["feature"]),
                    "shap":     f["shap"],
                    "positive": f["shap"] > 0,
                }
                for f in top_factors
            ]

            return {
                "contributions":  contributions,
                "top_factors":    top_factors,
                "explanation":    explanation,
                "waterfall_data": waterfall,
                "shap_available": True,
            }

        except Exception as e:
            logger.error(f"[SHAP] Error computing values: {e}")
            return self._fallback_explanation()

    # ── Human-readable explanation builder ────────────────────────────────────
    def _build_explanation(
        self,
        top_factors: List[Dict],
        predicted_label: str,
    ) -> str:
        """Build a specific, non-vague explanation from SHAP contributions."""

        risk_label = predicted_label.upper()
        icon_map   = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
        icon       = icon_map.get(risk_label, "⚪")

        # Separate into increasing and reducing factors
        risk_drivers   = [f for f in top_factors if f["shap"] > HIGH_CONTRIB_THRESHOLD]
        risk_reducers  = [f for f in top_factors if f["shap"] < -HIGH_CONTRIB_THRESHOLD]
        minor_factors  = [f for f in top_factors
                          if MED_CONTRIB_THRESHOLD <= abs(f["shap"]) <= HIGH_CONTRIB_THRESHOLD]

        parts = []

        if risk_drivers:
            driver_strs = [f["description"] for f in risk_drivers[:3]]
            parts.append(f"Key risk drivers: {', '.join(driver_strs)}")

        if minor_factors:
            minor_strs = [f["description"] for f in minor_factors[:2]]
            parts.append(f"Contributing factors: {', '.join(minor_strs)}")

        if risk_reducers:
            reducer_strs = [f["description"] for f in risk_reducers[:2]]
            parts.append(f"Mitigating factors: {', '.join(reducer_strs)}")

        if not parts:
            parts.append("Multiple moderate factors contribute equally to this prediction")

        body = ". ".join(parts) + "."
        return f"{icon} {risk_label} RISK — {body}"

    def _fallback_explanation(self) -> Dict:
        return {
            "contributions":  {},
            "top_factors":    [],
            "explanation":    "⚪ Explanation unavailable — SHAP explainer not loaded.",
            "waterfall_data": [],
            "shap_available": False,
        }

    # ── What-if comparison ────────────────────────────────────────────────────
    def compare_scenarios(
        self,
        base_vector:  np.ndarray,
        alt_vector:   np.ndarray,
        class_idx:    int,
    ) -> Dict[str, Any]:
        """
        Compare SHAP contributions between a base scenario and an alternative.
        Used for 'what-if' simulation in the UI.
        Returns: delta per feature showing what changed the risk.
        """
        if not self._loaded:
            return {"error": "SHAP not loaded"}

        try:
            def _extract(sv, idx):
                if isinstance(sv, list):
                    return np.array(sv[idx][0])
                return sv[0, :, idx]

            sv_base   = self._explainer.shap_values(base_vector.reshape(1, -1))
            sv_alt    = self._explainer.shap_values(alt_vector.reshape(1, -1))
            shap_base = _extract(sv_base, class_idx)
            shap_alt  = _extract(sv_alt,  class_idx)
            delta = shap_alt - shap_base
            feat_names = self._feat_cols

            changes = sorted(
                [
                    {
                        "feature":     feat_names[i],
                        "description": FEATURE_DESCRIPTIONS.get(feat_names[i], feat_names[i]),
                        "delta_shap":  round(float(delta[i]), 5),
                        "direction":   "↑" if delta[i] > 0 else "↓",
                    }
                    for i in range(len(feat_names))
                    if abs(delta[i]) > 0.01
                ],
                key=lambda x: abs(x["delta_shap"]),
                reverse=True,
            )
            return {"changes": changes[:8], "total_delta": round(float(delta.sum()), 4)}

        except Exception as e:
            return {"error": str(e)}


# ─── Singleton ────────────────────────────────────────────────────────────────
shap_explainer = SHAPExplainer()