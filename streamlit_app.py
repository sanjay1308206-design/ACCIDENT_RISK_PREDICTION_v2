"""
app/streamlit_app.py  —  AI Road Accident Risk Predictor v2
Full SHAP-powered explanation panel with waterfall chart,
factor bars, narrative reasoning, and what-if simulation.
"""

import os, sys, time, json, tempfile, warnings
warnings.filterwarnings("ignore")

# ── path fix so imports work from any working directory ──────────────────────
_APP_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_APP_DIR)
for _p in [_ROOT_DIR, _APP_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import streamlit as st
import requests
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium

# ── Page config (MUST be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title = "AI Road Accident Risk Predictor v2",
    page_icon  = "🛣️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# STYLING
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── risk badges ── */
.risk-badge {
    display: flex; align-items: center; gap: 14px;
    padding: 18px 28px; border-radius: 12px;
    font-size: 2rem; font-weight: 700; letter-spacing: .03em;
    margin: 10px 0; width: 100%;
}
.risk-High   { background: linear-gradient(135deg,#ff1744 0%,#d50000 100%);
               color: #fff; box-shadow: 0 6px 24px rgba(229,57,53,.40); }
.risk-Medium { background: linear-gradient(135deg,#ff6f00 0%,#e65100 100%);
               color: #fff; box-shadow: 0 6px 24px rgba(255,111,0,.35); }
.risk-Low    { background: linear-gradient(135deg,#00c853 0%,#1b5e20 100%);
               color: #fff; box-shadow: 0 6px 24px rgba(0,200,83,.35); }

/* ── SHAP factor bars ── */
.shap-row {
    display: flex; align-items: center; gap: 10px;
    padding: 6px 10px; margin: 3px 0;
    background: #f8fafc; border-radius: 8px;
    font-size: .84rem; border: 1px solid #e2e8f0;
}
.shap-label { width: 200px; color: #334155; font-weight: 500; flex-shrink: 0; }
.shap-value { width: 54px; text-align: right; font-family:'DM Mono',monospace;
               font-size:.80rem; font-weight:600; flex-shrink:0; }
.shap-bar-wrap { flex: 1; height: 16px; background:#e2e8f0;
                  border-radius: 8px; overflow: hidden; }
.shap-bar-fill { height: 100%; border-radius: 8px; transition: width .5s ease; }
.shap-pos { background: linear-gradient(90deg,#ef4444,#dc2626); }
.shap-neg { background: linear-gradient(90deg,#22c55e,#16a34a); }
.shap-dir { font-size:.75rem; width: 22px; text-align:center; flex-shrink:0; }

/* ── explanation card ── */
.expl-card {
    background: #fff; border-radius: 12px;
    border: 1px solid #e2e8f0;
    padding: 20px 24px; margin: 8px 0;
    box-shadow: 0 2px 8px rgba(0,0,0,.06);
}
.expl-title {
    font-size: 1rem; font-weight: 700; color: #0f172a;
    margin-bottom: 10px; display: flex; align-items: center; gap: 8px;
}
.expl-body { font-size: .9rem; color: #475569; line-height: 1.65; }
.driver-chip {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: .78rem; font-weight: 600; margin: 2px 3px;
    background: #fee2e2; color: #b91c1c;
}
.safe-chip {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: .78rem; font-weight: 600; margin: 2px 3px;
    background: #dcfce7; color: #15803d;
}
.neutral-chip {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: .78rem; font-weight: 600; margin: 2px 3px;
    background: #fef9c3; color: #854d0e;
}

/* ── metric cards ── */
.metric-grid { display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin: 12px 0; }
.metric-card {
    background: #fff; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: 14px 16px; text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,.05);
}
.metric-label { font-size: .75rem; color: #94a3b8; font-weight: 500;
                 text-transform: uppercase; letter-spacing: .06em; }
.metric-value { font-size: 1.5rem; font-weight: 700; color: #0f172a; margin-top: 4px; }

/* ── prob chips ── */
.prob-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 10px; margin: 10px 0; }
.prob-chip {
    padding: 12px 8px; border-radius: 10px; text-align: center;
    font-weight: 700; font-size: .9rem; border: 2px solid transparent;
}

/* ── weather badge ── */
.w-badge { display:inline-flex; align-items:center; gap:6px;
           padding: 4px 14px; border-radius: 20px; font-size: .82rem; font-weight: 600; }
.w-api      { background: #dbeafe; color: #1d4ed8; }
.w-manual   { background: #ede9fe; color: #6d28d9; }
.w-fallback { background: #fef3c7; color: #92400e; }

/* ── section header ── */
.sec-header {
    font-size: 1.05rem; font-weight: 700; color: #0f172a;
    padding: 8px 0 4px; border-bottom: 2px solid #e2e8f0;
    margin: 16px 0 10px; display: flex; align-items: center; gap: 8px;
}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
API_URL = os.getenv("API_URL", "http://localhost:8000")

RISK_CSS    = {"High":"risk-High","Medium":"risk-Medium","Low":"risk-Low"}
RISK_ICON   = {"High":"🔴","Medium":"🟡","Low":"🟢"}
RISK_COLOR  = {"High":"#ef4444","Medium":"#f97316","Low":"#22c55e"}
FOLIUM_COL  = {"High":"red","Medium":"orange","Low":"green"}

CITIES = {
    "Bangalore":(12.9716,77.5946),"Chennai":(13.0827,80.2707),
    "Delhi":(28.6139,77.2090),"Mumbai":(19.0760,72.8777),
    "Hyderabad":(17.3850,78.4867),"Pune":(18.5204,73.8567),
    "Coimbatore":(11.0168,76.9558),"Kolkata":(22.5726,88.3639),
}

FEATURE_DESCRIPTIONS = {
    "is_night":           "Nighttime driving (22:00–05:00)",
    "highway_night":      "Highway + nighttime combo",
    "speed_weather":      "High speed + bad weather",
    "fog_low_vis":        "Fog + low visibility combo",
    "rain_night":         "Rain + nighttime combo",
    "is_bad_weather":     "Adverse weather conditions",
    "is_foggy":           "Foggy conditions",
    "is_rainy":           "Rain or snow",
    "is_highway":         "Highway road type",
    "road_risk":          "Road type risk level",
    "visibility_risk":    "Visibility risk level",
    "is_low_vis":         "Low visibility",
    "weather_risk":       "Weather severity",
    "weather_vis_product":"Weather × visibility hazard",
    "speed_low_vis":      "High speed + low visibility",
    "is_high_speed":      "High speed road (≥80 km/h)",
    "density_risk":       "Traffic density level",
    "is_high_traffic":    "High traffic density",
    "speed_norm":         "Normalised speed",
    "hour_bucket":        "Time period of day",
    "is_rush":            "Rush hour (07-09 or 17-19)",
    "is_evening":         "Evening hours (18:00–21:00)",
    "hour_sin":           "Hour (cyclic sine)",
    "hour_cos":           "Hour (cyclic cosine)",
    "hour":               "Hour of day",
    "geo_risk_score":     "Geo-spatial risk score",
    "city_risk":          "City accident rate index",
    "rush_high_traffic":  "Rush hour + high traffic",
    "latitude":           "Location latitude",
    "longitude":          "Location longitude",
}

# ═══════════════════════════════════════════════════════════════════════════════
# DIRECT PIPELINE (fallback when API is down)
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_pipeline():
    """Load inference engine once and cache it."""
    try:
        from src.pipeline.inference import engine, PredictRequest
        if not engine._ready:
            engine.load()
        return engine, PredictRequest
    except Exception as e:
        return None, None

def run_direct(payload: dict, manual: bool) -> dict:
    engine, PredictRequest = load_pipeline()
    if engine is None:
        return {"error": "Pipeline not available — run train.py first"}
    try:
        from src.pipeline.inference import PredictRequest as PR
        req = PR(
            latitude        = payload["latitude"],
            longitude       = payload["longitude"],
            hour            = payload["hour"],
            weather         = payload.get("weather"),
            road_type       = payload["road_type"],
            traffic_density = payload["traffic_density"],
            visibility      = payload.get("visibility", "medium"),
            speed_limit     = payload["speed_limit"],
            vehicle_count   = payload.get("vehicle_count", 60),
            day_of_week     = payload["day_of_week"],
            city            = payload["city"],
            use_live_weather= not manual,
        )
        return engine.predict(req).to_dict()
    except Exception as e:
        return {"error": str(e)}

# ═══════════════════════════════════════════════════════════════════════════════
# API HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def api_predict(payload: dict, manual: bool) -> dict:
    endpoint = "/predict/manual" if manual else "/predict"
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception:
        return run_direct(payload, manual)

def api_get(endpoint: str) -> dict:
    try:
        r = requests.get(f"{API_URL}{endpoint}", timeout=8)
        r.raise_for_status()
        return r.json()
    except:
        return {}

# ═══════════════════════════════════════════════════════════════════════════════
# SHAP EXPLANATION ENGINE (runs locally when needed)
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def get_shap_explainer_local():
    """Load SHAP explainer directly from disk (bypasses API)."""
    try:
        import joblib
        from config.settings import SHAP_EXPLAINER, FEATURES_PATH, MODEL_PATH, ENCODER_PATH
        import xgboost as xgb, shap

        model     = joblib.load(MODEL_PATH)
        encoder   = joblib.load(ENCODER_PATH)
        feat_cols = joblib.load(FEATURES_PATH)

        # Save/reload as Booster (UnicodeDecodeError fix)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = f.name
        model.save_model(tmp)
        booster = xgb.Booster()
        booster.load_model(tmp)
        os.unlink(tmp)
        explainer = shap.TreeExplainer(booster)

        return explainer, feat_cols, list(encoder.classes_)
    except Exception as e:
        return None, None, None


def compute_shap_explanation(features_used: dict, risk_level: str, probability: float) -> dict:
    """
    Compute SHAP values directly in the Streamlit process.
    This is called when top_factors is empty (SHAP fallback was used by API/engine).
    """
    explainer, feat_cols, classes = get_shap_explainer_local()
    if explainer is None or feat_cols is None:
        return {}

    try:
        import shap, xgboost as xgb
        # Build feature vector in correct order
        fv = np.array(
            [float(features_used.get(c, 0)) for c in feat_cols],
            dtype=float
        ).reshape(1, -1)

        raw_shap = explainer.shap_values(fv)

        # Determine predicted class index
        risk_cap = risk_level.capitalize()
        cls_idx  = classes.index(risk_cap) if risk_cap in classes else 0

        # Handle shape formats
        if isinstance(raw_shap, list):
            class_shap = np.array(raw_shap[cls_idx][0])
        elif raw_shap.ndim == 3:
            class_shap = raw_shap[0, :, cls_idx]
        else:
            class_shap = raw_shap[0]

        # Build sorted factor list
        factors = []
        for i, col in enumerate(feat_cols):
            sv = float(class_shap[i])
            if abs(sv) < 1e-6:
                continue
            factors.append({
                "feature":     col,
                "description": FEATURE_DESCRIPTIONS.get(col, col.replace("_"," ").title()),
                "value":       round(float(features_used.get(col, 0)), 4),
                "shap":        round(sv, 5),
                "direction":   "↑ increases risk" if sv > 0 else "↓ reduces risk",
            })

        factors.sort(key=lambda x: abs(x["shap"]), reverse=True)
        return {
            "top_factors":    factors[:12],
            "all_factors":    factors,
            "shap_available": True,
        }
    except Exception as e:
        return {"error": str(e), "shap_available": False}


def build_narrative(risk: str, top_factors: list, probability: float,
                    weather_used: str, road_type: str, hour: int) -> str:
    """Build a rich, specific, human-readable narrative explanation."""
    risk_up = risk.upper()
    icon    = RISK_ICON.get(risk, "⚪")

    drivers  = [f for f in top_factors if f.get("shap", 0) > 0.05][:4]
    reducers = [f for f in top_factors if f.get("shap", 0) < -0.05][:2]

    # Build cause sentences
    cause_parts = []
    for f in drivers:
        desc = f["description"]
        sv   = f["shap"]
        if sv > 0.30:   strength = "strongly driven by"
        elif sv > 0.15: strength = "significantly influenced by"
        else:           strength = "affected by"
        cause_parts.append(f"{strength} **{desc}**")

    if cause_parts:
        causes_str = "; ".join(cause_parts[:3])
        narrative  = f"The prediction is {causes_str}."
    else:
        narrative  = f"Multiple factors contribute to this {risk} risk assessment."

    # Mitigation
    if reducers:
        red_strs = [f['description'] for f in reducers]
        narrative += f" Mitigating factors include: {', '.join(red_strs)}."

    # Context
    time_ctx = "nighttime" if hour >= 22 or hour <= 5 else \
               "morning rush" if 6 <= hour <= 9 else \
               "evening rush" if 17 <= hour <= 19 else "daytime"
    narrative += f" Conditions: {time_ctx} on a {road_type} road in {weather_used} weather."

    return f"{icon} **{risk_up} RISK** (confidence {probability:.1%})\n\n{narrative}"


# ═══════════════════════════════════════════════════════════════════════════════
# SHAP VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════
def render_shap_waterfall(top_factors: list):
    """Render animated SHAP waterfall bar chart using HTML."""
    if not top_factors:
        st.info("No SHAP factors available.")
        return

    max_abs = max(abs(f["shap"]) for f in top_factors) or 1.0
    rows_html = ""
    for f in top_factors[:10]:
        sv       = f["shap"]
        desc     = f.get("description", f["feature"])
        pct      = min(abs(sv) / max_abs * 100, 100)
        color_cls= "shap-pos" if sv > 0 else "shap-neg"
        dir_sym  = "▲" if sv > 0 else "▼"
        val_col  = "#dc2626" if sv > 0 else "#16a34a"
        rows_html += f"""
        <div class="shap-row">
            <span class="shap-label">{desc[:32]}</span>
            <span class="shap-dir" style="color:{val_col}">{dir_sym}</span>
            <div class="shap-bar-wrap">
                <div class="shap-bar-fill {color_cls}" style="width:{pct:.1f}%"></div>
            </div>
            <span class="shap-value" style="color:{val_col}">{sv:+.3f}</span>
        </div>"""

    st.markdown(f"""
    <div>
        <div style="display:flex;justify-content:space-between;
             font-size:.72rem;color:#94a3b8;padding:0 0 4px 210px;font-weight:500;">
            <span>▲ INCREASES RISK</span>
            <span>▼ REDUCES RISK</span>
        </div>
        {rows_html}
        <div style="font-size:.72rem;color:#94a3b8;margin-top:8px;text-align:center">
            Bar width = relative SHAP contribution magnitude
        </div>
    </div>""", unsafe_allow_html=True)


def render_factor_chips(top_factors: list):
    """Render driver / reducer / neutral chips."""
    drivers   = [f for f in top_factors if f.get("shap",0) > 0.05]
    reducers  = [f for f in top_factors if f.get("shap",0) < -0.05]
    moderate  = [f for f in top_factors if -0.05 <= f.get("shap",0) <= 0.05]

    html = ""
    if drivers:
        html += "<b style='font-size:.82rem;color:#dc2626'>Risk Drivers:</b>&nbsp;"
        for f in drivers[:5]:
            html += f'<span class="driver-chip">{f["description"][:28]}</span>'
        html += "<br/>"
    if reducers:
        html += "<b style='font-size:.82rem;color:#16a34a'>Mitigating:</b>&nbsp;"
        for f in reducers[:3]:
            html += f'<span class="safe-chip">{f["description"][:28]}</span>'
        html += "<br/>"
    if moderate:
        html += "<b style='font-size:.82rem;color:#92400e'>Minor factors:</b>&nbsp;"
        for f in moderate[:3]:
            html += f'<span class="neutral-chip">{f["description"][:28]}</span>'

    if html:
        st.markdown(html, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛣️ Accident Risk\n### Predictor v2")
    st.markdown("---")

    st.markdown("**📍 Quick Location**")
    sel_city = st.selectbox("City", list(CITIES.keys()), index=0)
    def_lat, def_lon = CITIES[sel_city]

    st.markdown("---")
    mode = st.radio("🌦️ Weather Mode",
                    ["🌐 Auto (Live API)", "✋ Manual Input"])
    manual_weather = "Manual" in mode

    st.markdown("---")
    st.markdown("**System Status**")
    health = api_get("/health")
    if health.get("status") == "healthy":
        st.success("✅ API Connected")
    else:
        st.warning("⚠️ Direct pipeline mode")
    st.caption(f"Model: {'✅' if health.get('model_loaded') else '🔄'}")
    st.caption(f"SHAP:  {'✅' if health.get('shap_loaded')  else '🔄'}")
    st.caption(f"Geo:   {'✅' if health.get('geo_loaded')   else '🔄'}")

    st.markdown("---")
    view_mode = st.radio("View", ["🔍 Predict", "🗺️ Risk Heatmap", "🎮 Simulation"])


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TITLE
# ═══════════════════════════════════════════════════════════════════════════════
st.title("🛣️ AI Road Accident Risk Predictor v2")
st.caption("XGBoost · SHAP Explainability · Real-time Weather · Geo-spatial Intelligence")


# ═══════════════════════════════════════════════════════════════════════════════
# VIEW 1 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
if "Predict" in view_mode:
    col_form, col_result = st.columns([1, 1.45], gap="large")

    # ── INPUT FORM ──────────────────────────────────────────────────────────
    with col_form:
        st.subheader("📋 Input Parameters")
        with st.form("predict_form"):
            c1, c2 = st.columns(2)
            with c1:
                lat = st.number_input("Latitude",  value=def_lat, format="%.5f")
            with c2:
                lon = st.number_input("Longitude", value=def_lon, format="%.5f")

            hour = st.slider("🕐 Hour of Day", 0, 23, 22)
            period = ("🌙 Night" if hour>=22 or hour<=5 else
                      "🌅 Morning Rush" if 6<=hour<=9 else
                      "🌆 Evening Rush" if 17<=hour<=19 else "☀️ Daytime")
            st.caption(f"{period} — {hour:02d}:00")

            c3, c4 = st.columns(2)
            with c3:
                road_type = st.selectbox("Road Type",
                    ["highway","urban","rural","residential","intersection"],
                    format_func=lambda x: {"highway":"🛣️ Highway","urban":"🏙️ Urban",
                        "rural":"🌾 Rural","residential":"🏘️ Residential",
                        "intersection":"🚦 Intersection"}[x])
                traffic = st.selectbox("Traffic Density", ["low","medium","high"],
                    format_func=lambda x:{"low":"🟢 Low","medium":"🟡 Medium","high":"🔴 High"}[x],
                    index=1)
                speed = st.selectbox("Speed Limit (km/h)", [30,50,60,80,100,120], index=1)
            with c4:
                vehicles = st.number_input("Vehicle Count", 1, 200, 60)
                day = st.selectbox("Day", ["mon","tue","wed","thu","fri","sat","sun"],
                    format_func=str.capitalize, index=4)
                city_name = st.selectbox("City", list(CITIES.keys()),
                    index=list(CITIES.keys()).index(sel_city))

            if manual_weather:
                st.markdown("**🌦️ Manual Weather**")
                mw1, mw2 = st.columns(2)
                with mw1:
                    weather_m = st.selectbox("Weather",
                        ["clear","rain","fog","snow","windy"],
                        format_func=lambda x:{"clear":"☀️ Clear","rain":"🌧️ Rain",
                            "fog":"🌫️ Fog","snow":"❄️ Snow","windy":"💨 Windy"}[x])
                with mw2:
                    vis_m = st.selectbox("Visibility", ["high","medium","low"],
                        format_func=lambda x:f"👁️ {x.capitalize()}", index=1)
            else:
                st.info("🌐 Weather auto-fetched from OpenWeatherMap")

            submitted = st.form_submit_button(
                "🔍 Predict Risk", use_container_width=True, type="primary")

    # ── RESULTS ──────────────────────────────────────────────────────────────
    with col_result:
        if submitted:
            payload = {
                "latitude": lat, "longitude": lon, "hour": hour,
                "road_type": road_type, "traffic_density": traffic,
                "speed_limit": speed, "vehicle_count": int(vehicles),
                "day_of_week": day, "city": city_name.lower(),
            }
            if manual_weather:
                payload["weather"]    = weather_m
                payload["visibility"] = vis_m

            with st.spinner("🤖 Running prediction pipeline …"):
                result = api_predict(payload, manual=manual_weather)
                if result and "error" not in result:
                    st.session_state["result"]  = result
                    st.session_state["payload"] = payload
                    st.session_state["hour"]     = hour
                    st.session_state["road_type"]= road_type
                elif result.get("error"):
                    st.error(f"Error: {result['error']}")

        result    = st.session_state.get("result", {})
        s_payload = st.session_state.get("payload", {})
        s_hour    = st.session_state.get("hour", hour)
        s_road    = st.session_state.get("road_type", road_type)

        if not result:
            st.info("👆 Fill in parameters and click **Predict Risk**")
            # Default map
            m0 = folium.Map(location=[def_lat, def_lon], zoom_start=13,
                            tiles="CartoDB positron")
            folium.Marker([def_lat,def_lon],
                popup="📍 Selected location",
                icon=folium.Icon(color="blue")).add_to(m0)
            st_folium(m0, width="100%", height=280, key="default_map")
        else:
            risk       = result.get("risk_level", "Low")
            prob       = result.get("probability", 0.0)
            probs      = result.get("probabilities", {})
            w_used     = result.get("weather_used", "clear")
            w_src      = result.get("weather_source", "manual")
            w_det      = result.get("weather_details", {})
            geo_s      = result.get("geo_risk_score", 0.5)
            nearby     = result.get("nearby_accidents", 0)
            features   = result.get("features_used", {})
            top_factors= result.get("top_factors", [])
            expl_text  = result.get("explanation", "")

            # ── If SHAP not available from API, compute locally ────────────
            if not top_factors or len(top_factors) == 0:
                with st.spinner("🔬 Computing SHAP values …"):
                    shap_data = compute_shap_explanation(features, risk, prob)
                    if shap_data.get("shap_available"):
                        top_factors = shap_data.get("top_factors", [])
                        result["top_factors"] = top_factors

            # ── MAP ───────────────────────────────────────────────────────
            m = folium.Map(location=[lat,lon], zoom_start=13,
                           tiles="CartoDB positron")
            folium.Circle([lat,lon], radius=450,
                color=RISK_COLOR[risk], fill=True,
                fill_opacity=0.22, weight=2).add_to(m)
            folium.Marker([lat,lon],
                popup=f"{RISK_ICON[risk]} {risk} Risk ({prob:.1%})",
                tooltip=f"{risk} Risk — click for details",
                icon=folium.Icon(color=FOLIUM_COL[risk],
                                 icon="exclamation-sign")).add_to(m)
            st_folium(m, width="100%", height=240, key="result_map")

            # ── RISK BADGE ────────────────────────────────────────────────
            st.markdown(
                f'<div class="risk-badge {RISK_CSS[risk]}">'
                f'<span>{RISK_ICON[risk]}</span>'
                f'<span>{risk.upper()} RISK</span>'
                f'<span style="margin-left:auto;opacity:.85">{prob:.1%}</span>'
                f'</div>', unsafe_allow_html=True)

            # ── WEATHER BADGE ─────────────────────────────────────────────
            w_cls   = {"api":"w-api","cache":"w-api",
                       "manual":"w-manual","fallback":"w-fallback"}.get(w_src,"w-fallback")
            w_label = {"api":"🌐 Live","cache":"🌐 Cached",
                       "manual":"✋ Manual","fallback":"⚠️ Fallback"}.get(w_src,"")
            st.markdown(
                f'<span class="w-badge {w_cls}">{w_label}: {w_used}</span>',
                unsafe_allow_html=True)
            if w_det.get("temperature_c"):
                st.caption(f"🌡️ {w_det['temperature_c']}°C · "
                           f"💧 {w_det.get('humidity_pct',0):.0f}% · "
                           f"💨 {w_det.get('wind_speed_kmh',0)} km/h")

            # ── METRIC CARDS ──────────────────────────────────────────────
            st.markdown(f"""
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-label">Confidence</div>
                    <div class="metric-value">{prob:.1%}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Geo Risk</div>
                    <div class="metric-value">{geo_s:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Nearby Acc.</div>
                    <div class="metric-value">{nearby}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Road Type</div>
                    <div class="metric-value" style="font-size:1rem">
                        {s_road.capitalize()}</div>
                </div>
            </div>""", unsafe_allow_html=True)

            # ── PROBABILITY BREAKDOWN ─────────────────────────────────────
            if probs:
                cols = st.columns(len(probs))
                for i, (cls, p) in enumerate(sorted(probs.items())):
                    c = RISK_COLOR.get(cls, "#999")
                    cols[i].markdown(
                        f'<div class="prob-chip" style="background:{c}18;'
                        f'color:{c};border-color:{c}">'
                        f'{cls}<br/><span style="font-size:1.3rem">{p:.1%}</span>'
                        f'</div>', unsafe_allow_html=True)

            # ══════════════════════════════════════════════════════════════
            # AI EXPLANATION SECTION — FULL SHAP PANEL
            # ══════════════════════════════════════════════════════════════
            st.markdown('<div class="sec-header">🧠 AI Explanation</div>',
                        unsafe_allow_html=True)

            tab1, tab2, tab3 = st.tabs(
                ["📖 Narrative", "📊 SHAP Waterfall", "🔬 Factor Details"])

            # ── TAB 1: Narrative explanation ──────────────────────────────
            with tab1:
                if top_factors:
                    narrative = build_narrative(
                        risk, top_factors, prob, w_used, s_road, s_hour)
                    st.markdown(
                        f'<div class="expl-card">'
                        f'<div class="expl-title">🎯 AI Risk Assessment</div>'
                        f'<div class="expl-body">{narrative}</div>'
                        f'</div>', unsafe_allow_html=True)
                    render_factor_chips(top_factors)
                else:
                    # Fallback to rule-based text
                    st.markdown(
                        f'<div class="expl-card">'
                        f'<div class="expl-body">{expl_text}</div>'
                        f'</div>', unsafe_allow_html=True)
                    st.caption("ℹ️ SHAP model not found — showing rule-based explanation. "
                               "Run `python src/pipeline/improved_pipeline.py` to generate SHAP.")

            # ── TAB 2: SHAP Waterfall ─────────────────────────────────────
            with tab2:
                if top_factors:
                    st.markdown("**Feature contributions to this prediction "
                                "(SHAP values — larger bar = stronger influence)**")
                    render_shap_waterfall(top_factors)

                    # Matplotlib SHAP summary (optional, richer chart)
                    if st.checkbox("Show detailed SHAP summary chart", value=False):
                        try:
                            import matplotlib
                            matplotlib.use("Agg")
                            import matplotlib.pyplot as plt, shap

                            explainer, feat_cols, classes = get_shap_explainer_local()
                            if explainer and features:
                                fv = np.array(
                                    [float(features.get(c,0)) for c in feat_cols]
                                ).reshape(1,-1)
                                raw = explainer.shap_values(fv)
                                cls_idx = classes.index(risk.capitalize()) \
                                          if risk.capitalize() in classes else 0
                                sv2d = np.abs(raw).mean(axis=2) \
                                       if raw.ndim==3 else np.abs(raw)
                                fig, ax = plt.subplots(figsize=(8,5))
                                shap.summary_plot(sv2d, fv,
                                    feature_names=[FEATURE_DESCRIPTIONS.get(c,c)
                                                   for c in feat_cols],
                                    plot_type="bar", show=False)
                                st.pyplot(fig, use_container_width=True)
                                plt.close()
                        except Exception as e:
                            st.caption(f"Chart unavailable: {e}")
                else:
                    st.info("SHAP values not available. Run the training pipeline to enable SHAP.")

            # ── TAB 3: Factor Details Table ───────────────────────────────
            with tab3:
                if top_factors:
                    import pandas as pd
                    rows = []
                    for f in top_factors[:15]:
                        sv  = f["shap"]
                        rows.append({
                            "Feature":      f.get("description", f["feature"]),
                            "Value":        f.get("value", ""),
                            "SHAP Impact":  round(sv, 5),
                            "Direction":    "🔺 Risk ↑" if sv>0 else "🔻 Risk ↓",
                            "Strength":     "High" if abs(sv)>0.20
                                            else "Medium" if abs(sv)>0.08 else "Low",
                        })
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True, hide_index=True,
                        column_config={
                            "SHAP Impact": st.column_config.NumberColumn(format="%.5f"),
                            "Strength":    st.column_config.TextColumn(),
                        })

                    st.caption(
                        "**SHAP (SHapley Additive exPlanations):** Each value shows "
                        "how much that feature pushed the prediction toward or away "
                        "from the predicted risk class. Positive = increases risk, "
                        "Negative = reduces risk.")
                else:
                    st.info("Run training pipeline to enable SHAP feature details.")


# ═══════════════════════════════════════════════════════════════════════════════
# VIEW 2 — HEATMAP
# ═══════════════════════════════════════════════════════════════════════════════
elif "Heatmap" in view_mode:
    st.subheader("🗺️ Accident Risk Heatmap")
    ctrl, mapv = st.columns([1, 2.6])

    with ctrl:
        sev_filter = st.selectbox("Show severity",
            ["All","High only","Medium only","Low only"])
        show_zones = st.checkbox("High-risk zone markers", value=True)
        if st.button("🔄 Refresh"):
            st.cache_data.clear()

        st.markdown("**Legend**")
        for lbl,col in [("High 🔴","#ef4444"),
                         ("Medium 🟡","#f97316"),
                         ("Low 🟢","#22c55e")]:
            st.markdown(f'<span style="color:{col};font-weight:600">{lbl}</span>',
                        unsafe_allow_html=True)

    with mapv:
        sev_map = {"All":"","High only":"high","Medium only":"medium","Low only":"low"}
        sev_q   = sev_map[sev_filter]
        hm_data = api_get(f"/geo/heatmap?severity={sev_q}")
        zones   = api_get("/geo/high-risk-zones") if show_zones else {}

        if not hm_data.get("data"):
            try:
                from src.geo.geo_intelligence import geo_intel
                if not geo_intel._fitted: geo_intel.load()
                hm_pts   = geo_intel.get_heatmap_data(sev_q or None)
                zone_list= geo_intel.get_high_risk_zones()
            except:
                hm_pts, zone_list = [], []
        else:
            hm_pts   = hm_data.get("data", [])
            zone_list= zones.get("zones", [])

        centre = list(CITIES.get(sel_city, (20.0,78.0)))
        m2 = folium.Map(location=centre, zoom_start=5, tiles="CartoDB dark_matter")

        if hm_pts:
            HeatMap(hm_pts, radius=14, blur=11, max_zoom=13,
                    gradient={"0.2":"blue","0.5":"yellow","0.8":"orange","1.0":"red"}
                    ).add_to(m2)

        if show_zones:
            for z in (zone_list or [])[:40]:
                folium.CircleMarker(
                    [z["centroid_lat"], z["centroid_lon"]],
                    radius=8, color="#ef4444", fill=True,
                    fill_color="#ef4444", fill_opacity=0.75,
                    popup=folium.Popup(
                        f"<b>⚠️ High-Risk Zone</b><br/>"
                        f"City: {z.get('city','?')}<br/>"
                        f"Risk: {z['risk_score']:.2f}<br/>"
                        f"Accidents: {z['accident_count']}<br/>"
                        f"High %: {z.get('high_pct',0):.0f}%",
                        max_width=180),
                    tooltip=f"⚠️ {z.get('city','Zone')} risk={z['risk_score']:.2f}"
                ).add_to(m2)

        st_folium(m2, width="100%", height=540, key="heatmap")

        if zone_list:
            import pandas as pd
            st.markdown(f"**{len(zone_list)} high-risk zones identified**")
            df_z = pd.DataFrame(zone_list)[
                ["city","risk_score","accident_count","high_pct"]].head(8)
            df_z.columns = ["City","Risk Score","Accidents","High %"]
            st.dataframe(df_z, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# VIEW 3 — SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════
elif "Simulation" in view_mode:
    st.subheader("🎮 What-If Risk Simulation")
    st.caption("Change one factor at a time to see how accident risk changes.")

    s1, s2 = st.columns(2)

    def sim_inputs(label, key, defaults, col):
        with col:
            st.markdown(f"**{label}**")
            h  = st.slider("Hour", 0, 23, defaults["hour"], key=f"{key}_h")
            w  = st.selectbox("Weather", ["clear","rain","fog","snow","windy"],
                              index=defaults.get("wi",0), key=f"{key}_w")
            r  = st.selectbox("Road",    ["urban","highway","rural","residential","intersection"],
                              index=defaults.get("ri",0), key=f"{key}_r")
            sp = st.selectbox("Speed",   [30,50,60,80,100,120],
                              index=defaults.get("si",1), key=f"{key}_sp")
            v  = st.selectbox("Visibility",["high","medium","low"],
                              index=defaults.get("vi",0), key=f"{key}_v")
            t  = st.selectbox("Traffic", ["low","medium","high"],
                              index=defaults.get("ti",1), key=f"{key}_t")
            return {"latitude":def_lat,"longitude":def_lon,"hour":h,
                    "weather":w,"road_type":r,"traffic_density":t,
                    "speed_limit":sp,"vehicle_count":70,
                    "visibility":v,"day_of_week":"fri","city":sel_city.lower()}

    base_p = sim_inputs("📋 Scenario A — Base",        "a",
                         {"hour":14,"wi":0,"ri":0,"si":1,"vi":0,"ti":1}, s1)
    alt_p  = sim_inputs("⚡ Scenario B — Alternative", "b",
                         {"hour":23,"wi":2,"ri":1,"si":4,"vi":2,"ti":2}, s2)

    if st.button("⚡ Compare Scenarios", use_container_width=True, type="primary"):
        with st.spinner("Running both scenarios …"):
            r_a = api_predict(base_p, manual=True)
            r_b = api_predict(alt_p,  manual=True)

        if r_a and r_b and "error" not in r_a and "error" not in r_b:
            st.markdown("---")
            st.subheader("📊 Comparison")

            rc1, rc2 = st.columns(2)
            for col_r, res, lbl in [(rc1,r_a,"Scenario A"),(rc2,r_b,"Scenario B")]:
                with col_r:
                    risk_ = res.get("risk_level","?")
                    prob_ = res.get("probability",0)
                    st.markdown(
                        f'<div class="risk-badge {RISK_CSS.get(risk_,"risk-Low")}">'
                        f'{RISK_ICON.get(risk_,"")} {lbl}: {risk_} ({prob_:.1%})'
                        f'</div>', unsafe_allow_html=True)

                    tfs = res.get("top_factors",[])
                    if not tfs:
                        feat_ = res.get("features_used",{})
                        shap_ = compute_shap_explanation(feat_, risk_, prob_)
                        tfs   = shap_.get("top_factors",[])

                    if tfs:
                        st.markdown("**Top 5 factors:**")
                        for f in tfs[:5]:
                            sv    = f.get("shap",0)
                            icon_ = "🔺" if sv>0 else "🔻"
                            col_  = "#dc2626" if sv>0 else "#16a34a"
                            st.markdown(
                                f'<span style="color:{col_};font-size:.85rem">'
                                f'{icon_} {f["description"][:35]} '
                                f'({sv:+.3f})</span><br/>',
                                unsafe_allow_html=True)

            # Risk change alert
            risk_order = {"Low":0,"Medium":1,"High":2}
            ra_risk = r_a.get("risk_level","Low")
            rb_risk = r_b.get("risk_level","Low")
            if ra_risk != rb_risk:
                if risk_order.get(rb_risk,0) > risk_order.get(ra_risk,0):
                    st.error(f"⚠️ Risk INCREASED: {ra_risk} → {rb_risk}")
                else:
                    st.success(f"✅ Risk DECREASED: {ra_risk} → {rb_risk}")
            else:
                st.info(f"ℹ️ Same risk level: {ra_risk}")

            # Input diff table
            import pandas as pd
            diff_rows = []
            for k in ["hour","weather","road_type","speed_limit","visibility","traffic_density"]:
                va, vb = base_p.get(k,""), alt_p.get(k,"")
                diff_rows.append({
                    "Factor": k.replace("_"," ").title(),
                    "Scenario A": va, "Scenario B": vb,
                    "Changed": "⚡ Yes" if str(va)!=str(vb) else "—"})
            st.dataframe(pd.DataFrame(diff_rows),
                         use_container_width=True, hide_index=True)


# ── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("AI Road Accident Risk Predictor v2 · XGBoost + SHAP + LangGraph + "
           "OpenWeatherMap · For research use only")
