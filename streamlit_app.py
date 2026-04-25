"""
app/streamlit_app.py — Production Streamlit UI v2.
Features:
  - Auto weather fetch with live badge
  - Folium heatmap + high-risk zone markers
  - SHAP waterfall chart
  - What-if simulation panel
  - Prediction history log
"""

import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import requests
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
import pandas as pd

# ─── Config ───────────────────────────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://localhost:8000")

RISK_COLOR = {"High": "#E53935", "Medium": "#FFB300", "Low": "#43A047"}
RISK_ICON  = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
FOLIUM_COLOR = {"High": "red", "Medium": "orange", "Low": "green"}

CITIES = {
    "Bangalore": (12.97, 77.59), "Chennai": (13.08, 80.27),
    "Delhi": (28.61, 77.20), "Mumbai": (19.07, 72.87),
    "Hyderabad": (17.39, 78.49), "Pune": (18.52, 73.85),
    "Coimbatore": (11.00, 76.96), "Jaipur": (26.91, 75.79),
}

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "AI Road Accident Risk Predictor v2",
    page_icon  = "🛣️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.risk-badge { display:inline-block; padding:10px 28px; border-radius:8px;
  font-size:1.8rem; font-weight:700; letter-spacing:.05em; margin:8px 0; }
.risk-High   { background:#FFEBEE; color:#B71C1C; border:2px solid #E53935; }
.risk-Medium { background:#FFF8E1; color:#E65100; border:2px solid #FFB300; }
.risk-Low    { background:#E8F5E9; color:#1B5E20; border:2px solid #43A047; }

.shap-bar { height:22px; border-radius:4px; display:inline-block; }
.factor-row { display:flex; align-items:center; gap:10px; margin:4px 0;
  font-size:.88rem; padding:4px 8px; background:#f8f9fa; border-radius:6px; }
.weather-badge { display:inline-block; padding:3px 12px; border-radius:20px;
  font-size:.82rem; font-weight:600; }
.weather-api  { background:#E3F2FD; color:#1565C0; }
.weather-manual { background:#F3E5F5; color:#6A1B9A; }
.weather-fallback { background:#FFF3E0; color:#E65100; }
.sim-card { background:#F8F9FA; border-radius:10px; padding:16px; border:1px solid #e0e0e0; }
</style>
""", unsafe_allow_html=True)


# ─── API helpers ──────────────────────────────────────────────────────────────
def api_predict(payload: dict, manual=False) -> dict:
    endpoint = "/predict/manual" if manual else "/predict"
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        # Direct pipeline fallback
        try:
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from src.pipeline.inference import engine, PredictRequest
            from src.weather.weather_client import weather_client
            if not engine._ready:
                engine.load()
            req = PredictRequest(
                latitude=payload["latitude"], longitude=payload["longitude"],
                hour=payload["hour"], weather=payload.get("weather"),
                road_type=payload["road_type"], traffic_density=payload["traffic_density"],
                visibility=payload.get("visibility","medium"),
                speed_limit=payload["speed_limit"], vehicle_count=payload["vehicle_count"],
                day_of_week=payload["day_of_week"], city=payload["city"],
                use_live_weather=not manual,
            )
            return engine.predict(req).to_dict()
        except Exception as e2:
            st.error(f"Prediction failed: {e2}")
            return {}


def api_get(endpoint: str) -> dict:
    try:
        r = requests.get(f"{API_URL}{endpoint}", timeout=10)
        r.raise_for_status()
        return r.json()
    except:
        return {}


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛣️ Accident Risk\n### Predictor v2")
    st.markdown("---")
    
    # City quick-select
    st.markdown("**📍 Quick Location**")
    selected_city = st.selectbox("City", list(CITIES.keys()), index=0)
    default_lat, default_lon = CITIES[selected_city]

    st.markdown("---")
    mode = st.radio("🌦️ Weather Mode", ["🌐 Auto (Live API)", "✋ Manual Input"])
    manual_weather = "Manual" in mode

    st.markdown("---")
    st.markdown("**System Status**")
    health = api_get("/health")
    if health:
        st.success("✅ API Connected") if health.get("status") == "healthy" else st.warning("⚠️ API Degraded")
        st.caption(f"Model: {'✅' if health.get('model_loaded') else '❌'}")
        st.caption(f"SHAP:  {'✅' if health.get('shap_loaded') else '❌'}")
        st.caption(f"Geo:   {'✅' if health.get('geo_loaded') else '❌'}")
    else:
        st.warning("API not connected — using direct pipeline")

    st.markdown("---")
    view_mode = st.radio("View", ["🔍 Predict", "🗺️ Risk Heatmap", "🎮 Simulation"])


# ─── MAIN TITLE ───────────────────────────────────────────────────────────────
st.title("🛣️ AI Road Accident Risk Predictor v2")
st.caption("Real-time weather · Geo-spatial intelligence · SHAP explainability · What-if simulation")


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 1: PREDICT
# ══════════════════════════════════════════════════════════════════════════════
if "Predict" in view_mode:
    col_form, col_result = st.columns([1, 1.4], gap="large")

    with col_form:
        st.subheader("📋 Input Parameters")
        with st.form("predict_form"):
            c1, c2 = st.columns(2)
            with c1:
                lat = st.number_input("Latitude",  value=default_lat, format="%.5f")
            with c2:
                lon = st.number_input("Longitude", value=default_lon, format="%.5f")

            hour = st.slider("🕐 Hour of Day", 0, 23, 22)
            st.caption(f"{'🌙 Night' if hour>=22 or hour<=5 else '🌅 Morning rush' if 6<=hour<=9 else '🌆 Evening rush' if 17<=hour<=21 else '☀️ Daytime'} — {hour:02d}:00")

            c3, c4 = st.columns(2)
            with c3:
                road_type = st.selectbox("Road Type", ["highway","urban","rural","residential","intersection"],
                    format_func=lambda x: {"highway":"🛣️ Highway","urban":"🏙️ Urban","rural":"🌾 Rural",
                                           "residential":"🏘️ Residential","intersection":"🚦 Intersection"}[x])
                traffic   = st.selectbox("Traffic", ["low","medium","high"],
                    format_func=lambda x: {"low":"🟢 Low","medium":"🟡 Medium","high":"🔴 High"}[x], index=1)
                speed     = st.selectbox("Speed Limit (km/h)", [30,50,60,80,100,120], index=1)
            with c4:
                vehicles  = st.number_input("Vehicle Count", 1, 200, 60)
                day       = st.selectbox("Day", ["mon","tue","wed","thu","fri","sat","sun"],
                    format_func=lambda x: x.capitalize(), index=4)
                city_name = st.selectbox("City", list(CITIES.keys()),
                    index=list(CITIES.keys()).index(selected_city))

            if manual_weather:
                st.markdown("**🌦️ Manual Weather**")
                c5, c6 = st.columns(2)
                with c5:
                    weather_m = st.selectbox("Weather",
                        ["clear","rain","fog","snow","windy"],
                        format_func=lambda x: {"clear":"☀️ Clear","rain":"🌧️ Rain",
                            "fog":"🌫️ Fog","snow":"❄️ Snow","windy":"💨 Windy"}[x])
                with c6:
                    vis_m = st.selectbox("Visibility", ["high","medium","low"],
                        format_func=lambda x: {"high":"👁️ High","medium":"👁️ Medium","low":"👁️ Low"}[x], index=1)
            else:
                st.info("🌐 Weather will be fetched automatically from OpenWeatherMap")

            submitted = st.form_submit_button("🔍 Predict Risk", use_container_width=True, type="primary")

    with col_result:
        st.subheader("📊 Results")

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

            with st.spinner("🤖 Running AI pipeline …"):
                result = api_predict(payload, manual=manual_weather)
                if result:
                    st.session_state["last_result"] = result
                    st.session_state["last_lat"]    = lat
                    st.session_state["last_lon"]    = lon
        else:
            result = st.session_state.get("last_result", {})
            lat    = st.session_state.get("last_lat", default_lat)
            lon    = st.session_state.get("last_lon", default_lon)

        if result:
            risk  = result.get("risk_level", "Low")
            prob  = result.get("probability", 0.0)
            probs = result.get("probabilities", {})
            expl  = result.get("explanation", "")
            geo_s = result.get("geo_risk_score", 0.5)
            w_src = result.get("weather_source", "manual")
            w_det = result.get("weather_details", {})
            nearby = result.get("nearby_accidents", 0)
            top_factors = result.get("top_factors", [])
            waterfall   = result.get("waterfall_data", [])

            # ── Map ───────────────────────────────────────────────────────────
            m = folium.Map(location=[lat, lon], zoom_start=13, tiles="CartoDB positron")
            folium.Circle([lat, lon], radius=400,
                color=RISK_COLOR.get(risk,"blue"), fill=True,
                fill_opacity=0.25, weight=2).add_to(m)
            folium.Marker(
                [lat, lon],
                popup=f"{RISK_ICON.get(risk,'')} {risk} Risk ({prob:.1%})",
                icon=folium.Icon(color=FOLIUM_COLOR.get(risk,"blue"), icon="exclamation-sign")
            ).add_to(m)
            st_folium(m, width="100%", height=260, key="predict_map")

            # ── Risk badge ────────────────────────────────────────────────────
            st.markdown(
                f'<div class="risk-badge risk-{risk}">'
                f'{RISK_ICON.get(risk,"")}  {risk.upper()} RISK &nbsp; {prob:.1%}'
                f'</div>', unsafe_allow_html=True
            )

            # ── Weather badge ─────────────────────────────────────────────────
            w_cls = {"api":"weather-api","cache":"weather-api","manual":"weather-manual"}.get(w_src,"weather-fallback")
            w_label = {"api":"🌐 Live","cache":"🌐 Cached","manual":"✋ Manual","fallback":"⚠️ Fallback"}.get(w_src,"")
            w_name  = w_det.get("weather", result.get("weather_used", ""))
            st.markdown(
                f'<span class="weather-badge {w_cls}">{w_label} weather: {w_name}</span>',
                unsafe_allow_html=True
            )
            if w_det.get("temperature_c"):
                st.caption(f"🌡️ {w_det['temperature_c']}°C · 💧 {w_det.get('humidity_pct',0):.0f}% humidity · "
                           f"💨 {w_det.get('wind_speed_kmh',0)} km/h")

            # ── Metrics ───────────────────────────────────────────────────────
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence",    f"{prob:.1%}")
            m2.metric("Geo Risk",      f"{geo_s:.2f}")
            m3.metric("Nearby Acc.",   nearby)
            m4.metric("Road Type",     road_type.capitalize())

            # ── Probability chips ─────────────────────────────────────────────
            if probs:
                cols = st.columns(len(probs))
                for i, (cls, p) in enumerate(sorted(probs.items())):
                    c = RISK_COLOR.get(cls, "#999")
                    cols[i].markdown(
                        f'<div style="background:{c}20;color:{c};border:1px solid {c};'
                        f'text-align:center;padding:8px;border-radius:6px;font-weight:600">'
                        f'{cls}<br/>{p:.1%}</div>', unsafe_allow_html=True
                    )

            st.markdown("---")

            # ── Explanation ───────────────────────────────────────────────────
            st.markdown("**🧠 AI Explanation**")
            st.info(expl)

            # ── SHAP Waterfall ────────────────────────────────────────────────
            if waterfall:
                st.markdown("**📊 Feature Contributions (SHAP)**")
                max_abs = max(abs(f["shap"]) for f in waterfall) or 1
                for f in waterfall[:8]:
                    shap_val = f["shap"]
                    pct      = abs(shap_val) / max_abs * 100
                    color    = "#E53935" if shap_val > 0 else "#43A047"
                    label    = f["feature"]
                    direction = "▲" if shap_val > 0 else "▼"
                    st.markdown(
                        f'<div class="factor-row">'
                        f'<span style="width:190px;font-size:.82rem">{label}</span>'
                        f'<div class="shap-bar" style="width:{pct:.0f}%;background:{color};opacity:.8"></div>'
                        f'<span style="color:{color};font-weight:600">{direction} {abs(shap_val):.3f}</span>'
                        f'</div>', unsafe_allow_html=True
                    )
                st.caption("Red ▲ = increases risk · Green ▼ = reduces risk")
            elif top_factors:
                st.markdown("**🔍 Top Risk Factors**")
                for f in top_factors[:5]:
                    dir_icon = "🔺" if f.get("shap",0) > 0 else "🔻"
                    st.markdown(f"- {dir_icon} **{f['description']}**")

        else:
            st.info("👆 Fill inputs and click **Predict Risk**")


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 2: HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
elif "Heatmap" in view_mode:
    st.subheader("🗺️ Accident Risk Heatmap")

    col_ctrl, col_map = st.columns([1, 2.5])
    with col_ctrl:
        sev_filter = st.selectbox("Show severity", ["All", "High only", "Medium only"])
        show_zones = st.checkbox("Show high-risk zone markers", value=True)
        st.markdown("---")
        st.markdown("**Legend**")
        st.markdown("🔴 High risk clusters")
        st.markdown("🟡 Medium risk areas")
        st.markdown("🟢 Low risk locations")
        st.markdown("---")
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()

    with col_map:
        with st.spinner("Loading geo data …"):
            sev_map = {"All": None, "High only": "high", "Medium only": "medium"}
            hm_data = api_get(f"/geo/heatmap?severity={sev_map[sev_filter] or ''}")
            zones   = api_get("/geo/high-risk-zones") if show_zones else {}

        # Fallback: generate from local data
        if not hm_data.get("data"):
            try:
                from src.geo.geo_intelligence import geo_intel
                if not geo_intel._fitted:
                    geo_intel.load()
                hm_points = geo_intel.get_heatmap_data()
                zone_list = geo_intel.get_high_risk_zones()
            except:
                hm_points = []
                zone_list = []
        else:
            hm_points = hm_data.get("data", [])
            zone_list = zones.get("zones", [])

        # Build map
        centre = CITIES.get(selected_city, (20.0, 78.0))
        m2 = folium.Map(location=list(centre), zoom_start=5, tiles="CartoDB dark_matter")

        if hm_points:
            HeatMap(
                hm_points,
                radius=15, blur=12, max_zoom=13,
                gradient={"0.2": "blue", "0.5": "yellow", "0.8": "orange", "1.0": "red"}
            ).add_to(m2)

        if show_zones and zone_list:
            for zone in zone_list[:30]:
                folium.CircleMarker(
                    location=[zone["centroid_lat"], zone["centroid_lon"]],
                    radius=8,
                    color="#E53935", fill=True, fill_color="#E53935", fill_opacity=0.7,
                    popup=folium.Popup(
                        f"<b>High-Risk Zone</b><br/>"
                        f"City: {zone.get('city','?')}<br/>"
                        f"Risk score: {zone['risk_score']:.2f}<br/>"
                        f"Accidents: {zone['accident_count']}<br/>"
                        f"High severity: {zone['high_pct']:.0f}%",
                        max_width=200
                    ),
                    tooltip=f"⚠️ {zone.get('city','Zone')} — risk {zone['risk_score']:.2f}"
                ).add_to(m2)

        st_folium(m2, width="100%", height=550, key="heatmap")

        if zone_list:
            st.markdown(f"**{len(zone_list)} high-risk zones identified**")
            df_zones = pd.DataFrame(zone_list)[
                ["city","centroid_lat","centroid_lon","risk_score","accident_count","high_pct"]
            ].head(10)
            df_zones.columns = ["City","Lat","Lon","Risk Score","Accidents","High %"]
            st.dataframe(df_zones, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# VIEW 3: SIMULATION / WHAT-IF
# ══════════════════════════════════════════════════════════════════════════════
elif "Simulation" in view_mode:
    st.subheader("🎮 What-If Simulation")
    st.caption("Change one factor at a time to see how risk changes dynamically.")

    sim_col1, sim_col2 = st.columns(2)

    def sim_form(label: str, key_prefix: str, defaults: dict, col):
        with col:
            st.markdown(f'<div class="sim-card"><b>{label}</b>', unsafe_allow_html=True)
            lat_s    = st.number_input("Latitude",  value=defaults["lat"],  key=f"{key_prefix}_lat",  format="%.5f")
            lon_s    = st.number_input("Longitude", value=defaults["lon"],  key=f"{key_prefix}_lon",  format="%.5f")
            hour_s   = st.slider("Hour", 0, 23, defaults["hour"],           key=f"{key_prefix}_hour")
            weather_s= st.selectbox("Weather", ["clear","rain","fog","snow","windy"],
                                    index=defaults.get("wi",0),             key=f"{key_prefix}_weather")
            road_s   = st.selectbox("Road",    ["urban","highway","rural","residential","intersection"],
                                    index=defaults.get("ri",0),             key=f"{key_prefix}_road")
            speed_s  = st.selectbox("Speed",   [30,50,60,80,100,120],
                                    index=defaults.get("si",1),             key=f"{key_prefix}_speed")
            vis_s    = st.selectbox("Visibility", ["high","medium","low"],
                                    index=defaults.get("vi",1),             key=f"{key_prefix}_vis")
            st.markdown('</div>', unsafe_allow_html=True)
            return {
                "latitude": lat_s, "longitude": lon_s, "hour": hour_s,
                "weather": weather_s, "road_type": road_s, "traffic_density": "medium",
                "speed_limit": speed_s, "vehicle_count": 60, "visibility": vis_s,
                "day_of_week": "fri", "city": "bangalore",
            }

    base_p = sim_form("📋 Base Scenario",        "base",
                       {"lat": default_lat, "lon": default_lon, "hour": 14, "wi":0,"ri":0,"si":1,"vi":0},
                       sim_col1)
    alt_p  = sim_form("⚡ Alternative Scenario", "alt",
                       {"lat": default_lat, "lon": default_lon, "hour": 23, "wi":2,"ri":1,"si":4,"vi":2},
                       sim_col2)

    if st.button("🔄 Compare Scenarios", use_container_width=True, type="primary"):
        with st.spinner("Running comparison …"):
            # Run both predictions
            r_base = api_predict(base_p, manual=True)
            r_alt  = api_predict(alt_p,  manual=True)

        if r_base and r_alt:
            st.markdown("---")
            st.subheader("📊 Comparison Results")

            rc1, rc2 = st.columns(2)
            for col_r, res, label in [(rc1, r_base, "Base"), (rc2, r_alt, "Alternative")]:
                with col_r:
                    risk = res.get("risk_level","?")
                    prob = res.get("probability",0)
                    st.markdown(
                        f'<div class="risk-badge risk-{risk}">'
                        f'{RISK_ICON.get(risk,"")} {label}: {risk} ({prob:.1%})'
                        f'</div>', unsafe_allow_html=True
                    )
                    st.caption(res.get("explanation","")[:120] + "…")

            # Risk change alert
            b_risk = r_base.get("risk_level","")
            a_risk = r_alt.get("risk_level","")
            if b_risk != a_risk:
                risk_order = {"Low":0,"Medium":1,"High":2}
                if risk_order.get(a_risk,0) > risk_order.get(b_risk,0):
                    st.error(f"⚠️ Risk INCREASED from {b_risk} → {a_risk}")
                else:
                    st.success(f"✅ Risk DECREASED from {b_risk} → {a_risk}")
            else:
                st.info(f"ℹ️ Risk level unchanged: {b_risk}")

            # Factor comparison table
            st.markdown("**📋 Input Comparison**")
            rows = []
            for key in ["hour","weather","road_type","speed_limit","visibility"]:
                v_b = base_p.get(key,"")
                v_a = alt_p.get(key,"")
                changed = "⚡ Changed" if str(v_b) != str(v_a) else "—"
                rows.append({"Factor": key, "Base": v_b, "Alternative": v_a, "Status": changed})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("AI Road Accident Risk Predictor v2 · XGBoost + SHAP + LangGraph + OpenWeatherMap · For research use only")