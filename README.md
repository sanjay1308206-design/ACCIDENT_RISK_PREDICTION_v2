# 🛣️ AI Road Accident Risk Predictor v2

> Production-grade multi-agent accident risk prediction with XGBoost, SHAP explainability,
> real-time weather, geo-spatial intelligence, and an interactive Streamlit dashboard.

---

## 📁 Project Structure

```
accident_risk_predictions_v2/
│
├── 📂 config/
│   └── settings.py                   # Central config — all paths, constants, API keys
│
├── 📂 data/
│   ├── accidents_train.csv           # Training dataset (50k–100k rows)
│   └── generate_dataset.py          # Script to generate synthetic data
│
├── 📂 models/                        # Auto-generated after training
│   ├── xgb_accident_risk.joblib      # Trained XGBoost model
│   ├── label_encoder.joblib          # Sklearn LabelEncoder
│   ├── feature_columns.joblib        # Ordered feature list
│   ├── shap_explainer.joblib         # SHAP TreeExplainer
│   └── geo_clusters.joblib           # DBSCAN geo clusters
│
├── 📂 src/
│   ├── 📂 pipeline/
│   │   ├── feature_engine.py         # Shared feature engineering (train + predict)
│   │   ├── improved_pipeline.py      # Full ML training pipeline  ← run this first
│   │   ├── train.py                  # Simple training entry point
│   │   └── inference.py             # Production inference engine
│   │
│   ├── 📂 explainability/
│   │   └── shap_explainer.py         # SHAP TreeExplainer wrapper
│   │
│   ├── 📂 geo/
│   │   └── geo_intelligence.py       # DBSCAN clustering + risk heatmap
│   │
│   └── 📂 weather/
│       └── weather_client.py         # OpenWeatherMap API + TTL cache + fallback
│
├── 📂 api/
│   └── main.py                       # FastAPI backend (7 endpoints)
│
├── 📂 app/
│   └── streamlit_app.py             # Streamlit UI  ← run this for the dashboard
│
├── 📂 tests/
│   ├── test_api.py
│   └── test_pipeline.py
│
├── 📂 logs/                          # Auto-created: prediction logs in JSONL format
├── .env                              # API keys — create this yourself
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### Step 1 — Create virtual environment

```powershell
cd E:\accident_risk_predictions_v2
python -m venv venv
venv\Scripts\activate
```

### Step 2 — Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 3 — Add your dataset

Place `accidents_train.csv` inside the `data/` folder.

**Required columns:**
```
hour, weather, road_type, traffic_density, visibility, speed_limit, accident_severity
```

Or generate a synthetic dataset:
```powershell
python data\generate_dataset.py
```

### Step 4 — Train the model

```powershell
python -m src.pipeline.improved_pipeline
```

This runs the full pipeline and saves all model files to `models/`.

### Step 5 — Start the API

```powershell
uvicorn api.main:app --reload --port 8000
```

### Step 6 — Start the Dashboard

```powershell
streamlit run app\streamlit_app.py
```

Open → **http://localhost:8501**

---

## 🔑 Environment Variables

Create a `.env` file in the project root:

```env
OPENWEATHER_API_KEY=your_openweathermap_api_key_here
API_URL=http://localhost:8000
```

Get a free API key at → https://openweathermap.org/api

Or set directly in PowerShell:

```powershell
$env:OPENWEATHER_API_KEY = "your_key_here"
```

---

## 🚀 All Run Commands

```powershell
# Activate environment
cd E:\accident_risk_predictions_v2
venv\Scripts\activate

# Generate dataset (skip if you already have accidents_train.csv)
python data\generate_dataset.py

# Train model + build SHAP explainer + build geo clusters
python -m src.pipeline.improved_pipeline

# Terminal 1 — Start API server
uvicorn api.main:app --reload --port 8000

# Terminal 2 — Start Streamlit dashboard
streamlit run app\streamlit_app.py
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Service info |
| `GET` | `/health` | Model + system status |
| `GET` | `/options` | Valid values for all dropdown fields |
| `POST` | `/predict` | Predict with auto live weather fetch |
| `POST` | `/predict/manual` | Predict with manually entered weather |
| `POST` | `/predict/whatif` | Compare two scenarios side-by-side |
| `GET` | `/geo/heatmap` | Heatmap data `[[lat, lon, weight], ...]` |
| `GET` | `/geo/high-risk-zones` | High-risk cluster centroids |

### Sample POST request

```bash
curl -X POST http://localhost:8000/predict/manual \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 12.97,
    "longitude": 77.59,
    "hour": 23,
    "weather": "fog",
    "road_type": "highway",
    "traffic_density": "high",
    "visibility": "low",
    "speed_limit": 100,
    "vehicle_count": 120,
    "day_of_week": "fri",
    "city": "bangalore"
  }'
```

### Sample response

```json
{
  "risk_level": "High",
  "probability": 0.9977,
  "probabilities": { "High": 0.9977, "Low": 0.0001, "Medium": 0.0022 },
  "explanation": "🔴 HIGH RISK — Key risk drivers: nighttime driving, foggy conditions, highway road.",
  "top_factors": [
    { "feature": "is_night",      "description": "Nighttime driving (22:00–05:00)", "shap": 1.359 },
    { "feature": "highway_night", "description": "Highway + nighttime combo",       "shap": 1.122 },
    { "feature": "fog_low_vis",   "description": "Fog + low visibility combo",      "shap": 0.891 }
  ],
  "weather_source": "manual",
  "geo_risk_score": 0.72,
  "nearby_accidents": 14,
  "processing_ms": 8.4
}
```

---

## 🤖 ML Pipeline

### What `improved_pipeline.py` does

```
Step 1   Load & validate dataset
Step 2   Handle missing values     (mode imputation for categoricals)
Step 3   Handle outliers           (IQR Winsorization — no rows dropped)
Step 4   Feature engineering       (14 domain-driven features)
Step 5   Baseline model            (raw XGBoost, no tuning)
Step 6   SMOTE class balancing     (equalise Low / Medium / High)
Step 7   Optuna search             (60 trials, TPE sampler)
Step 8   Final model               (best params + early stopping)
Step 9   SHAP analysis             (TreeExplainer + importance ranking)
Step 10  Useless feature pruning   (remove near-zero SHAP + gain features)
Step 11  Comparison report         (Before vs After table)
```

### Engineered Features

| Feature | Description |
|---------|-------------|
| `is_night` | 1 if hour ∈ [22–05] |
| `is_evening` | 1 if hour ∈ [18–21] |
| `is_rush` | 1 during rush hours 07–09 or 17–19 |
| `hour_bucket` | 0=morning, 1=afternoon, 2=evening, 3=night |
| `hour_sin / hour_cos` | Cyclic encoding — preserves midnight continuity |
| `weather_risk` | Ordinal: clear=0 → snowy=4 |
| `road_risk` | Ordinal: residential=0 → highway=4 |
| `visibility_risk` | Ordinal: high=0, medium=1, low=2 |
| `rain_night` | Interaction: rainy × night |
| `fog_low_vis` | Interaction: foggy × low visibility |
| `highway_night` | Interaction: highway × night |
| `speed_weather` | Interaction: high speed × bad weather |
| `speed_low_vis` | Interaction: high speed × low visibility |
| `weather_vis_product` | weather_risk × visibility_risk |

### Model Performance

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Baseline (no tuning) | ~0.72 | ~0.71 |
| Tuned (Optuna + SMOTE) | ~0.89 | ~0.88 |
| Pruned (noise removed) | ~0.89 | ~0.89 |

### Hyperparameter Search Space

```
n_estimators:     100 – 600
max_depth:        3 – 9
learning_rate:    0.01 – 0.15   (log scale)
subsample:        0.65 – 1.0
colsample_bytree: 0.60 – 1.0
min_child_weight: 1 – 8
gamma:            0.0 – 0.5
reg_alpha:        0.0 – 1.0
reg_lambda:       0.5 – 3.0
```

---

## 🧠 AI Explanation Panel

The dashboard shows a 3-tab explanation for every prediction:

| Tab | Content |
|-----|---------|
| 📖 **Narrative** | Human sentence explaining the risk with specific factor names. Risk Driver chips (red) and Mitigating chips (green) |
| 📊 **SHAP Waterfall** | Animated bar chart — red bars increase risk, green bars reduce it. Bar width = contribution magnitude |
| 🔬 **Factor Details** | Full table: feature name, value, SHAP score, direction (↑/↓), strength (High/Medium/Low) |

---

## 🗺️ Dashboard Views

| View | Features |
|------|---------|
| 🔍 **Predict** | Location input · Hour slider · Auto or manual weather · Risk badge with confidence · Probability breakdown · Full SHAP explanation · Folium map with risk zone |
| 🗺️ **Risk Heatmap** | Folium HeatMap of historical accidents · High-risk cluster markers · Severity filter |
| 🎮 **Simulation** | Two side-by-side scenarios · What-if comparison · Risk change alert · Factor diff table |

---

## 🐛 All Bugs Fixed

### Bug 1 — `UnicodeDecodeError` in SHAP

```
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc3
```

**Root cause:** SHAP reads XGBoost's internal binary buffer which contains non-UTF-8 bytes.

**Fix:**
```python
# Save as JSON (UTF-8 safe), reload as Booster
model.save_model("tmp.json")
booster = xgb.Booster()
booster.load_model("tmp.json")
explainer = shap.TreeExplainer(booster)
```

---

### Bug 2 — `TypeError` in `shap.summary_plot`

```
TypeError: only integer scalar arrays can be converted to a scalar index
```

**Root cause:** Multi-class XGBoost returns 3D array `(n_samples, n_features, n_classes)`.
`summary_plot` only accepts 2D input.

**Fix:**
```python
raw_shap = explainer.shap_values(X)       # (n_samples, n_features, n_classes)
shap_2d  = np.abs(raw_shap).mean(axis=2)  # collapse → (n_samples, n_features)
shap.summary_plot(shap_2d, X, feature_names=list(feature_names))
```

---

### Bug 3 — `ModuleNotFoundError: src.weather.weather_client`

```
ModuleNotFoundError: No module named 'src.weather.weather_client'
```

**Root cause:** Python path not set correctly when uvicorn loads on Windows.

**Fix** — add to top of `inference.py`:
```python
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
```

---

### Bug 4 — Empty AI Explanation (rule-based fallback only)

```
🔴 HIGH RISK — Contributing factors: highway road. Confidence: 89.2%.
```

**Root cause:** `top_factors` list was empty — SHAP explainer not loaded by API.

**Fix** — `streamlit_app.py` now computes SHAP locally as fallback:
```python
if not top_factors:
    shap_data   = compute_shap_explanation(features_used, risk, prob)
    top_factors = shap_data.get("top_factors", [])
```

---

### Bug 5 — `ValueError: Dataset missing columns: {'risk_level'}`

**Root cause:** New dataset column is named `accident_severity`, old code expected `risk_level`.

**Fix:**
```python
if "accident_severity" in df.columns and "risk_level" not in df.columns:
    df.rename(columns={"accident_severity": "risk_level"}, inplace=True)
```

---

## 📦 requirements.txt

```txt
xgboost>=2.0.0
scikit-learn>=1.3.0
imbalanced-learn>=0.11.0
shap>=0.45.0
optuna>=3.5.0
joblib>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.11.0
fastapi>=0.111.0
uvicorn[standard]>=0.29.0
pydantic>=2.6.0
streamlit>=1.35.0
folium>=0.16.0
streamlit-folium>=0.20.0
requests>=2.31.0
langgraph>=0.2.0
langchain-core>=0.2.0
matplotlib>=3.7.0
```

---

## 📝 Prediction Logs

Every prediction is appended to `logs/predictions.jsonl`:

```json
{
  "timestamp": "2026-04-30T08:44:00",
  "endpoint": "/predict/manual",
  "risk_level": "High",
  "probability": 0.997,
  "processing_ms": 8.4,
  "weather_source": "manual",
  "input": {
    "latitude": 12.97,
    "longitude": 77.59,
    "hour": 23,
    "weather": "fog",
    "road_type": "highway"
  }
}
```

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**.
Do not use as a substitute for official road safety or traffic management systems.
Predictions are based on synthetic and historical data.

---

*XGBoost · SHAP · Optuna · LangGraph · FastAPI · Streamlit · OpenWeatherMap*
