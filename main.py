"""
api/main.py — Production FastAPI backend v2.
Endpoints:
  GET  /health              → system health + model status
  GET  /options             → valid input values
  POST /predict             → full prediction (weather auto-fetched)
  POST /predict/manual      → prediction with manual weather input
  POST /predict/whatif      → compare two scenarios
  GET  /geo/heatmap         → heatmap data for map
  GET  /geo/high-risk-zones → high-risk cluster centroids
"""

import os, sys, logging, time, json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from config.settings import LOG_FILE, API_HOST, API_PORT
from src.pipeline.inference import engine, PredictRequest
from src.geo.geo_intelligence import geo_intel

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("accident_api")


def log_prediction(payload: dict):
    """Append prediction log entry as JSON line."""
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        **payload
    }
    try:
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        logger.warning(f"Log write failed: {e}")


# ─── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading inference engine …")
    try:
        engine.load()
        logger.info("Engine loaded successfully.")
    except FileNotFoundError as e:
        logger.error(f"Model not found: {e}")
    yield
    logger.info("API shutting down.")


# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "AI Road Accident Risk Predictor v2",
    description = (
        "Production-grade accident risk prediction with real-time weather, "
        "geo-spatial intelligence, SHAP explainability, and what-if simulation."
    ),
    version     = "2.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ─── Middleware: timing + logging ─────────────────────────────────────────────
@app.middleware("http")
async def request_timing(request: Request, call_next):
    t0       = time.time()
    response = await call_next(request)
    ms       = round((time.time() - t0) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(ms)
    logger.info(f"{request.method} {request.url.path} → {response.status_code} [{ms}ms]")
    return response


# ─── Pydantic schemas ─────────────────────────────────────────────────────────
VALID_WEATHER   = {"clear", "rain", "rainy", "fog", "foggy", "snow", "snowy", "windy"}
VALID_ROAD      = {"highway", "urban", "rural", "residential", "intersection"}
VALID_DENSITY   = {"low", "medium", "high"}
VALID_VISIBILITY= {"low", "medium", "high"}
VALID_DAYS      = {"mon","tue","wed","thu","fri","sat","sun"}


class PredictAutoRequest(BaseModel):
    """Prediction with automatic weather fetch from OpenWeather API."""
    latitude:        float = Field(..., ge=-90,  le=90,   example=12.97)
    longitude:       float = Field(..., ge=-180, le=180,  example=77.59)
    hour:            int   = Field(..., ge=0,    le=23,   example=22)
    road_type:       str   = Field("urban",                example="highway")
    traffic_density: str   = Field("medium",               example="high")
    speed_limit:     int   = Field(50,  ge=20,  le=120,   example=100)
    vehicle_count:   int   = Field(50,  ge=1,   le=200,   example=120)
    day_of_week:     str   = Field("mon",                  example="fri")
    city:            str   = Field("bangalore",            example="chennai")

    @field_validator("road_type")
    @classmethod
    def v_road(cls, v):
        if v.lower() not in VALID_ROAD: raise ValueError(f"road_type must be one of {VALID_ROAD}")
        return v.lower()

    @field_validator("traffic_density")
    @classmethod
    def v_density(cls, v):
        if v.lower() not in VALID_DENSITY: raise ValueError(f"traffic_density: {VALID_DENSITY}")
        return v.lower()

    @field_validator("day_of_week")
    @classmethod
    def v_day(cls, v):
        if v.lower()[:3] not in VALID_DAYS: raise ValueError(f"day_of_week: {VALID_DAYS}")
        return v.lower()[:3]


class PredictManualRequest(PredictAutoRequest):
    """Prediction with manually supplied weather (no API call)."""
    weather:    str = Field("clear",  example="rain")
    visibility: str = Field("medium", example="low")

    @field_validator("weather")
    @classmethod
    def v_weather(cls, v):
        if v.lower() not in VALID_WEATHER: raise ValueError(f"weather must be one of {VALID_WEATHER}")
        return v.lower()

    @field_validator("visibility")
    @classmethod
    def v_visibility(cls, v):
        if v.lower() not in VALID_VISIBILITY: raise ValueError(f"visibility: {VALID_VISIBILITY}")
        return v.lower()


class WhatIfRequest(BaseModel):
    base:        PredictManualRequest
    alternative: PredictManualRequest


# ─── Helper: schema → PredictRequest ─────────────────────────────────────────
def to_predict_request(schema, use_live_weather=True) -> PredictRequest:
    return PredictRequest(
        latitude         = schema.latitude,
        longitude        = schema.longitude,
        hour             = schema.hour,
        weather          = getattr(schema, "weather", None),
        road_type        = schema.road_type,
        traffic_density  = schema.traffic_density,
        visibility       = getattr(schema, "visibility", None),
        speed_limit      = schema.speed_limit,
        vehicle_count    = schema.vehicle_count,
        day_of_week      = schema.day_of_week,
        city             = schema.city,
        use_live_weather = use_live_weather,
    )


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["Info"])
async def root():
    return {"service": "AI Road Accident Risk Predictor v2", "docs": "/docs"}


@app.get("/health", tags=["Info"])
async def health():
    return {
        "status":        "healthy" if engine._ready else "degraded",
        "model_loaded":  engine._ready,
        "shap_loaded":   getattr(engine, "_ready", False),
        "geo_loaded":    geo_intel._fitted,
        "version":       "2.0.0",
    }


@app.get("/options", tags=["Info"])
async def options():
    return {
        "weather":          sorted(VALID_WEATHER),
        "road_type":        sorted(VALID_ROAD),
        "traffic_density":  sorted(VALID_DENSITY),
        "visibility":       sorted(VALID_VISIBILITY),
        "speed_limit":      [30, 50, 60, 80, 100, 120],
        "day_of_week":      list(VALID_DAYS),
    }


@app.post("/predict", tags=["Prediction"])
async def predict_auto(req: PredictAutoRequest, background_tasks: BackgroundTasks):
    """
    Full prediction with automatic real-time weather fetch.
    Set OPENWEATHER_API_KEY env variable to enable live weather.
    """
    if not engine._ready:
        raise HTTPException(503, "Model not loaded. Run train.py first.")
    try:
        result = engine.predict(to_predict_request(req, use_live_weather=True))
        response = result.to_dict()

        background_tasks.add_task(log_prediction, {
            "endpoint":   "/predict",
            "input":      req.model_dump(),
            "risk_level": result.risk_level,
            "probability": result.probability,
            "weather_source": result.weather_source,
            "processing_ms": result.processing_ms,
        })
        return response

    except Exception as e:
        logger.error(f"/predict error: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.post("/predict/manual", tags=["Prediction"])
async def predict_manual(req: PredictManualRequest, background_tasks: BackgroundTasks):
    """Prediction with manually specified weather and visibility."""
    if not engine._ready:
        raise HTTPException(503, "Model not loaded.")
    try:
        result = engine.predict(to_predict_request(req, use_live_weather=False))
        background_tasks.add_task(log_prediction, {
            "endpoint":    "/predict/manual",
            "input":       req.model_dump(),
            "risk_level":  result.risk_level,
            "probability": result.probability,
            "processing_ms": result.processing_ms,
        })
        return result.to_dict()
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/predict/whatif", tags=["Simulation"])
async def whatif(req: WhatIfRequest):
    """
    Compare two scenarios side-by-side.
    Returns risk for both + SHAP delta showing what changed.
    """
    if not engine._ready:
        raise HTTPException(503, "Model not loaded.")
    try:
        return engine.whatif_compare(
            to_predict_request(req.base,        use_live_weather=False),
            to_predict_request(req.alternative, use_live_weather=False),
        )
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/geo/heatmap", tags=["Geo"])
async def heatmap(severity: Optional[str] = None):
    """Return heatmap data [[lat, lon, weight], ...]."""
    if not geo_intel._fitted:
        raise HTTPException(503, "Geo intelligence not loaded.")
    data = geo_intel.get_heatmap_data(severity_filter=severity)
    return {"count": len(data), "data": data[:5000]}  # cap at 5k for response size


@app.get("/geo/high-risk-zones", tags=["Geo"])
async def high_risk_zones():
    """Return high-risk cluster centroids with stats."""
    if not geo_intel._fitted:
        raise HTTPException(503, "Geo intelligence not loaded.")
    return {"zones": geo_intel.get_high_risk_zones()}


@app.exception_handler(Exception)
async def global_error_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": str(exc)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT, reload=True)