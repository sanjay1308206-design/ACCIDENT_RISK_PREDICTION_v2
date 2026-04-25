"""
config/settings.py — Central configuration for the entire system.
All paths, constants, and environment settings live here.
"""

import os
from pathlib import Path

# ── Base paths ────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models"
LOG_DIR    = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# ── Model artifacts ───────────────────────────────────────────────────────────
MODEL_PATH      = MODEL_DIR / "xgb_accident_risk.joblib"
ENCODER_PATH    = MODEL_DIR / "label_encoder.joblib"
FEATURES_PATH   = MODEL_DIR / "feature_columns.joblib"
SHAP_EXPLAINER  = MODEL_DIR / "shap_explainer.joblib"
GEO_CLUSTERS    = MODEL_DIR / "geo_clusters.joblib"

# ── Data ──────────────────────────────────────────────────────────────────────
ACCIDENTS_CSV   = DATA_DIR / "accidents.csv"

# ── Risk thresholds ───────────────────────────────────────────────────────────
RISK_LABELS     = ["Low", "Medium", "High"]
HIGH_RISK_PROB  = 0.60
MEDIUM_RISK_PROB = 0.40

# ── Weather API ───────────────────────────────────────────────────────────────
# Set via environment variable: export OPENWEATHER_API_KEY="your_key"
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
OPENWEATHER_URL     = "https://api.openweathermap.org/data/2.5/weather"
WEATHER_CACHE_TTL   = 600   # seconds (10 min)

# ── Geo clustering ────────────────────────────────────────────────────────────
DBSCAN_EPS         = 0.05   # ~5.5 km in lat/lon degrees
DBSCAN_MIN_SAMPLES = 5
HIGH_RISK_CLUSTER_THRESHOLD = 0.4   # fraction of high-severity in cluster

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE       = LOG_DIR / "predictions.jsonl"
LOG_LEVEL      = "INFO"

# ── API ───────────────────────────────────────────────────────────────────────
API_HOST       = "0.0.0.0"
API_PORT       = 8000
API_WORKERS    = 2

# ── Feature encoding maps (single source of truth) ───────────────────────────
WEATHER_MAP = {
    "clear": 0, "windy": 1, "rainy": 2, "rain": 2,
    "foggy": 3, "fog": 3, "snowy": 4, "snow": 4
}
ROAD_MAP = {
    "residential": 0, "urban": 1, "intersection": 2, "rural": 3, "highway": 4
}
DENSITY_MAP    = {"low": 0, "medium": 1, "high": 2}
VISIBILITY_MAP = {"high": 0, "medium": 1, "low": 2}
DAY_MAP        = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
CITY_RISK_MAP  = {
    "delhi": 5, "mumbai": 4, "kolkata": 4, "hyderabad": 3,
    "bangalore": 3, "chennai": 3, "pune": 2, "ahmedabad": 2,
    "jaipur": 2, "coimbatore": 1
}