"""
src/pipeline/inference.py — Production inference engine (Windows-compatible).
"""

import os, sys, logging, time

# ── Robust path fix: works whether run from project root or any subdirectory ──
_THIS_FILE   = os.path.abspath(__file__)                   # .../src/pipeline/inference.py
_PIPELINE_DIR = os.path.dirname(_THIS_FILE)               # .../src/pipeline/
_SRC_DIR      = os.path.dirname(_PIPELINE_DIR)            # .../src/
_ROOT_DIR     = os.path.dirname(_SRC_DIR)                 # .../accident_risk_predictions_v2/

for _p in [_ROOT_DIR, _SRC_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import joblib
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

from config.settings import MODEL_PATH, ENCODER_PATH, FEATURES_PATH
from src.pipeline.feature_engine import engineer_row, FEATURE_COLS
from src.explainability.shap_explainer import shap_explainer
from src.geo.geo_intelligence import geo_intel
from src.weather.weather_client import weather_client, WeatherData

logger = logging.getLogger("inference")


@dataclass
class PredictRequest:
    latitude:         float
    longitude:        float
    hour:             int
    weather:          Optional[str] = None
    road_type:        str  = "urban"
    traffic_density:  str  = "medium"
    visibility:       Optional[str] = None
    speed_limit:      int  = 50
    vehicle_count:    int  = 50
    day_of_week:      str  = "mon"
    city:             str  = "bangalore"
    use_live_weather: bool = True


@dataclass
class PredictResponse:
    risk_level:      str
    probability:     float
    probabilities:   Dict[str, float]
    explanation:     str
    top_factors:     List[Dict]
    waterfall_data:  List[Dict]
    weather_used:    str
    weather_source:  str
    weather_details: Dict[str, Any]
    geo_risk_score:  float
    nearby_accidents: int
    features_used:   Dict[str, float]
    processing_ms:   float
    timestamp:       float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "risk_level":      self.risk_level,
            "probability":     self.probability,
            "probabilities":   self.probabilities,
            "explanation":     self.explanation,
            "top_factors":     self.top_factors,
            "waterfall_data":  self.waterfall_data,
            "weather_used":    self.weather_used,
            "weather_source":  self.weather_source,
            "weather_details": self.weather_details,
            "geo_risk_score":  self.geo_risk_score,
            "nearby_accidents": self.nearby_accidents,
            "features_used":   self.features_used,
            "processing_ms":   self.processing_ms,
            "timestamp":       self.timestamp,
        }


class InferenceEngine:
    def __init__(self):
        self._model      = None
        self._label_enc  = None
        self._feat_cols  = None
        self._ready      = False

    def load(self):
        for path, name in [
            (MODEL_PATH,    "XGBoost model"),
            (ENCODER_PATH,  "LabelEncoder"),
            (FEATURES_PATH, "Feature columns"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{name} not found at {path}. Run `python src/pipeline/train.py` first."
                )

        self._model     = joblib.load(MODEL_PATH)
        self._label_enc = joblib.load(ENCODER_PATH)
        self._feat_cols = joblib.load(FEATURES_PATH)

        shap_explainer.load()
        geo_intel.load()

        self._ready = True
        logger.info(f"[Inference] Engine ready | Classes: {list(self._label_enc.classes_)}")

    def predict(self, req: PredictRequest) -> PredictResponse:
        if not self._ready:
            self.load()

        t0 = time.time()

        # ── Weather ───────────────────────────────────────────────────────────
        weather_data: Optional[WeatherData] = None
        if req.use_live_weather and req.weather is None:
            weather_data    = weather_client.fetch(req.latitude, req.longitude)
            weather_used    = weather_data.weather
            visibility_used = req.visibility or weather_data.visibility_category
            weather_source  = weather_data.source
            weather_details = weather_data.to_dict()
        else:
            weather_used    = req.weather or "clear"
            visibility_used = req.visibility or "medium"
            weather_source  = "manual"
            weather_details = {"weather": weather_used, "source": "manual"}

        # ── Geo ───────────────────────────────────────────────────────────────
        geo_score = geo_intel.get_risk_score(req.latitude, req.longitude)

        # ── Features ─────────────────────────────────────────────────────────
        features = engineer_row(
            latitude        = req.latitude,
            longitude       = req.longitude,
            hour            = req.hour,
            weather         = weather_used,
            road_type       = req.road_type,
            traffic_density = req.traffic_density,
            visibility      = visibility_used,
            speed_limit     = req.speed_limit,
            vehicle_count   = req.vehicle_count,
            day_of_week     = req.day_of_week,
            city            = req.city,
            geo_risk_score  = geo_score,
        )

        feature_vector = np.array(
            [features[col] for col in self._feat_cols], dtype=float
        )

        # ── Model ─────────────────────────────────────────────────────────────
        pred_idx    = int(self._model.predict(feature_vector.reshape(1, -1))[0])
        proba_arr   = self._model.predict_proba(feature_vector.reshape(1, -1))[0]
        risk_level  = self._label_enc.classes_[pred_idx].capitalize()
        probability = round(float(proba_arr[pred_idx]), 4)
        probabilities = {
            cls.capitalize(): round(float(proba_arr[i]), 4)
            for i, cls in enumerate(self._label_enc.classes_)
        }

        # ── SHAP ──────────────────────────────────────────────────────────────
        shap_result = shap_explainer.explain_row(
            feature_vector      = feature_vector,
            predicted_class_idx = pred_idx,
            label_classes       = list(self._label_enc.classes_),
        )
        if not shap_result["shap_available"]:
            shap_result["explanation"] = self._rule_based_explanation(
                risk_level, features, probability
            )

        processing_ms = round((time.time() - t0) * 1000, 2)

        # ── Nearby accidents count ────────────────────────────────────────────
        nearby = 0
        if geo_intel._fitted and geo_intel.clusters_df is not None:
            df = geo_intel.clusters_df
            nearby = int(len(df[
                (df["latitude"].between(req.latitude - 0.05, req.latitude + 0.05)) &
                (df["longitude"].between(req.longitude - 0.05, req.longitude + 0.05))
            ]))

        return PredictResponse(
            risk_level       = risk_level,
            probability      = probability,
            probabilities    = probabilities,
            explanation      = shap_result["explanation"],
            top_factors      = shap_result["top_factors"],
            waterfall_data   = shap_result["waterfall_data"],
            weather_used     = weather_used,
            weather_source   = weather_source,
            weather_details  = weather_details,
            geo_risk_score   = geo_score,
            nearby_accidents = nearby,
            features_used    = features,
            processing_ms    = processing_ms,
        )

    def predict_batch(self, requests: List[PredictRequest]) -> List[PredictResponse]:
        return [self.predict(r) for r in requests]

    def whatif_compare(
        self,
        base_req: PredictRequest,
        alt_req:  PredictRequest,
    ) -> Dict[str, Any]:
        base_resp = self.predict(base_req)
        alt_resp  = self.predict(alt_req)

        base_vec = np.array(
            [base_resp.features_used[c] for c in self._feat_cols], dtype=float
        )
        alt_vec  = np.array(
            [alt_resp.features_used[c] for c in self._feat_cols], dtype=float
        )
        base_idx = list(self._label_enc.classes_).index(base_resp.risk_level.lower())
        shap_delta = shap_explainer.compare_scenarios(base_vec, alt_vec, base_idx)

        return {
            "base":         base_resp.to_dict(),
            "alternative":  alt_resp.to_dict(),
            "risk_changed": base_resp.risk_level != alt_resp.risk_level,
            "shap_delta":   shap_delta,
        }

    @staticmethod
    def _rule_based_explanation(risk: str, features: Dict, prob: float) -> str:
        icon = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(risk, "⚪")
        causes = []
        if features.get("is_night"):           causes.append("nighttime driving")
        if features.get("is_foggy"):           causes.append("foggy conditions")
        if features.get("is_rainy"):           causes.append("rain or snow")
        if features.get("is_highway"):         causes.append("highway road")
        if features.get("is_low_visibility"):  causes.append("low visibility")
        if features.get("is_crowded"):         causes.append("heavy traffic")
        body = ", ".join(causes) if causes else "combined road conditions"
        return f"{icon} {risk.upper()} RISK — Contributing factors: {body}. Confidence: {prob:.1%}."


# ─── Singleton ────────────────────────────────────────────────────────────────
engine = InferenceEngine()