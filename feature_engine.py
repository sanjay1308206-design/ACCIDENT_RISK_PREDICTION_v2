"""
src/pipeline/feature_engine.py
Shared feature engineering used by BOTH training and inference.
This guarantees train/predict consistency — no feature drift.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import (
    WEATHER_MAP, ROAD_MAP, DENSITY_MAP,
    VISIBILITY_MAP, DAY_MAP, CITY_RISK_MAP
)

# ── Canonical feature column order (must never change after training) ─────────
FEATURE_COLS: List[str] = [
    # Coordinates
    "latitude", "longitude",
    # Time
    "hour", "is_night", "is_evening", "is_rush",
    "hour_bucket", "day_enc", "is_weekend",
    # Weather
    "weather_enc", "is_rainy", "is_foggy", "is_bad_weather",
    # Road
    "road_enc", "is_highway",
    # Conditions
    "density_enc", "visibility_enc", "is_low_visibility",
    "speed_limit_norm", "is_high_speed",
    "vehicle_count_norm", "is_crowded",
    # Location risk
    "city_risk", "geo_risk_score",
    # Interactions
    "night_bad_weather", "highway_high_speed",
    "weather_vis_hazard", "night_crowded",
    "speed_weather_risk",
]


def _hour_bucket(h: int) -> int:
    if h >= 22 or h <= 5:  return 0   # night
    if 6  <= h <= 9:        return 1   # morning rush
    if 10 <= h <= 16:       return 2   # daytime
    return 3                            # evening rush


def engineer_row(
    latitude:         float,
    longitude:        float,
    hour:             int,
    weather:          str,
    road_type:        str,
    traffic_density:  str  = "medium",
    visibility:       str  = "medium",
    speed_limit:      int  = 50,
    vehicle_count:    int  = 50,
    day_of_week:      str  = "mon",
    city:             str  = "bangalore",
    geo_risk_score:   float = 0.5,    # injected by GeoIntelligence at inference
) -> Dict[str, float]:
    """
    Compute all features for a SINGLE row (used at inference time).
    Returns an ordered dict matching FEATURE_COLS exactly.
    """
    hour    = int(hour)
    w       = str(weather).lower().strip()
    road    = str(road_type).lower().strip()
    density = str(traffic_density).lower().strip()
    vis     = str(visibility).lower().strip()
    day     = str(day_of_week).lower().strip()[:3]
    city_k  = str(city).lower().strip()
    speed   = int(speed_limit)
    vcount  = int(vehicle_count)

    weather_enc       = WEATHER_MAP.get(w, 0)
    road_enc          = ROAD_MAP.get(road, 1)
    density_enc       = DENSITY_MAP.get(density, 1)
    visibility_enc    = VISIBILITY_MAP.get(vis, 1)
    day_enc           = DAY_MAP.get(day, 0)
    city_risk         = CITY_RISK_MAP.get(city_k, 2)

    is_night          = int(hour >= 22 or hour <= 5)
    is_evening        = int(18 <= hour <= 21)
    is_rush           = int((7 <= hour <= 9) or (17 <= hour <= 19))
    bucket            = _hour_bucket(hour)
    is_weekend        = int(day in ("sat", "sun"))
    is_rainy          = int(w in ("rain", "rainy", "snowy", "snow"))
    is_foggy          = int(w in ("fog", "foggy"))
    is_bad_weather    = int(weather_enc >= 2)
    is_highway        = int(road == "highway")
    is_low_vis        = int(vis == "low")
    speed_norm        = round(speed / 100.0, 3)
    is_high_speed     = int(speed >= 80)
    vcount_norm       = round(vcount / 200.0, 4)
    is_crowded        = int(vcount > 100)

    # Interaction features
    night_bad_weather  = is_night * is_bad_weather
    highway_high_speed = is_highway * is_high_speed
    weather_vis_hazard = is_bad_weather * is_low_vis
    night_crowded      = is_night * is_crowded
    speed_weather_risk = speed_norm * weather_enc  # continuous risk product

    return {
        "latitude":           float(latitude),
        "longitude":          float(longitude),
        "hour":               hour,
        "is_night":           is_night,
        "is_evening":         is_evening,
        "is_rush":            is_rush,
        "hour_bucket":        bucket,
        "day_enc":            day_enc,
        "is_weekend":         is_weekend,
        "weather_enc":        weather_enc,
        "is_rainy":           is_rainy,
        "is_foggy":           is_foggy,
        "is_bad_weather":     is_bad_weather,
        "road_enc":           road_enc,
        "is_highway":         is_highway,
        "density_enc":        density_enc,
        "visibility_enc":     visibility_enc,
        "is_low_visibility":  is_low_vis,
        "speed_limit_norm":   speed_norm,
        "is_high_speed":      is_high_speed,
        "vehicle_count_norm": vcount_norm,
        "is_crowded":         is_crowded,
        "city_risk":          city_risk,
        "geo_risk_score":     float(geo_risk_score),
        "night_bad_weather":  night_bad_weather,
        "highway_high_speed": highway_high_speed,
        "weather_vis_hazard": weather_vis_hazard,
        "night_crowded":      night_crowded,
        "speed_weather_risk": round(speed_weather_risk, 4),
    }


def engineer_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering to a full DataFrame (used at training time).
    Adds all derived columns. Returns enriched DataFrame.
    """
    df = df.copy()
    hour = df["hour"]
    w    = df["weather"].str.lower().str.strip()

    # Normalise optional columns if missing
    for col, default in [
        ("traffic_density", "medium"), ("visibility", "medium"),
        ("day_of_week", "mon"), ("city", "bangalore"),
    ]:
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].str.lower().str.strip()

    for col, default in [("speed_limit", 50), ("vehicle_count", 50)]:
        if col not in df.columns:
            df[col] = default
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default)

    if "geo_risk_score" not in df.columns:
        df["geo_risk_score"] = 0.5

    # Time
    df["is_night"]    = ((hour >= 22) | (hour <= 5)).astype(int)
    df["is_evening"]  = ((hour >= 18) & (hour <= 21)).astype(int)
    df["is_rush"]     = (((hour >= 7) & (hour <= 9)) | ((hour >= 17) & (hour <= 19))).astype(int)
    df["hour_bucket"] = hour.apply(_hour_bucket)
    df["day_enc"]     = df["day_of_week"].str[:3].map(DAY_MAP).fillna(0).astype(int)
    df["is_weekend"]  = df["day_of_week"].str[:3].isin(["sat", "sun"]).astype(int)

    # Weather
    df["weather_enc"]    = w.map(WEATHER_MAP).fillna(0).astype(int)
    df["is_rainy"]       = w.isin(["rain", "rainy", "snowy", "snow"]).astype(int)
    df["is_foggy"]       = w.isin(["fog", "foggy"]).astype(int)
    df["is_bad_weather"] = (df["weather_enc"] >= 2).astype(int)

    # Road
    df["road_enc"]   = df["road_type"].str.lower().map(ROAD_MAP).fillna(1).astype(int)
    df["is_highway"] = (df["road_type"].str.lower() == "highway").astype(int)

    # Conditions
    df["density_enc"]       = df["traffic_density"].map(DENSITY_MAP).fillna(1).astype(int)
    df["visibility_enc"]    = df["visibility"].map(VISIBILITY_MAP).fillna(1).astype(int)
    df["is_low_visibility"] = (df["visibility"] == "low").astype(int)
    df["speed_limit_norm"]  = (df["speed_limit"] / 100.0).round(3)
    df["is_high_speed"]     = (df["speed_limit"] >= 80).astype(int)
    df["vehicle_count_norm"]= (df["vehicle_count"] / 200.0).round(4)
    df["is_crowded"]        = (df["vehicle_count"] > 100).astype(int)

    # City
    df["city_risk"] = df["city"].map(CITY_RISK_MAP).fillna(2).astype(int)

    # Interactions
    df["night_bad_weather"]  = df["is_night"] * df["is_bad_weather"]
    df["highway_high_speed"] = df["is_highway"] * df["is_high_speed"]
    df["weather_vis_hazard"] = df["is_bad_weather"] * df["is_low_visibility"]
    df["night_crowded"]      = df["is_night"] * df["is_crowded"]
    df["speed_weather_risk"] = (df["speed_limit_norm"] * df["weather_enc"]).round(4)

    return df