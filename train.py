"""
src/pipeline/train.py — Production training pipeline.
Trains XGBoost, builds SHAP explainer, saves all artifacts atomically.
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import xgboost as xgb

from config.settings import (
    ACCIDENTS_CSV, MODEL_PATH, ENCODER_PATH, FEATURES_PATH,
    SHAP_EXPLAINER, MODEL_DIR
)
from src.pipeline.feature_engine import engineer_dataframe, FEATURE_COLS


# ─── 1. Load & validate ───────────────────────────────────────────────────────
def load_data(path=ACCIDENTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path,encoding="latin1",engine="python",on_bad_lines="skip")
    print(f"[Data] Loaded {len(df):,} rows × {df.shape[1]} cols")

    # Accept either target column name
    if "accident_severity" in df.columns and "risk_level" not in df.columns:
        df.rename(columns={"accident_severity": "risk_level"}, inplace=True)
        print("[Data] Renamed accident_severity → risk_level")

    assert "risk_level" in df.columns, "Need 'risk_level' or 'accident_severity' column"

    # Drop rows missing critical columns
    critical = ["latitude","longitude","hour","weather","road_type","risk_level"]
    before = len(df)
    df.dropna(subset=critical, inplace=True)
    if len(df) < before:
        print(f"[Data] Dropped {before-len(df)} rows with nulls")

    print(f"[Data] Class distribution:\n{df['risk_level'].value_counts().to_string()}")
    return df


# ─── 2. Build features ────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame):
    df = engineer_dataframe(df)
    label_enc = LabelEncoder()
    y = label_enc.fit_transform(df["risk_level"].str.capitalize())
    X = df[FEATURE_COLS].values
    print(f"[Features] Shape: {X.shape}  |  Classes: {list(label_enc.classes_)}")
    return X, y, label_enc


# ─── 3. Train ─────────────────────────────────────────────────────────────────
def train(X_train, y_train, n_classes: int) -> xgb.XGBClassifier:
    sample_weights = compute_sample_weight("balanced", y=y_train)

    model = xgb.XGBClassifier(
        n_estimators     = 600,
        max_depth        = 7,
        learning_rate    = 0.04,
        subsample        = 0.85,
        colsample_bytree = 0.80,
        min_child_weight = 3,
        gamma            = 0.15,
        reg_alpha        = 0.1,
        reg_lambda       = 1.5,
        use_label_encoder= False,
        eval_metric      = "mlogloss",
        num_class        = n_classes,
        random_state     = 42,
        n_jobs           = -1,
        tree_method      = "hist",
    )
    print("[Train] Fitting XGBoost …")
    model.fit(X_train, y_train, sample_weight=sample_weights, verbose=False)
    print("[Train] Done.")
    return model


# ─── 4. SHAP explainer ────────────────────────────────────────────────────────
def build_shap_explainer(model, X_train_sample):
    """Build and save TreeExplainer. Use a sample for speed."""
    print("[SHAP] Building TreeExplainer …")
    explainer = shap.TreeExplainer(model)
    # Validate it works
    _ = explainer.shap_values(X_train_sample[:10])
    print("[SHAP] Explainer ready.")
    return explainer


# ─── 5. Evaluate ─────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, label_enc):
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    mac_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    wtd_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n" + "═"*55)
    print("  EVALUATION RESULTS")
    print("═"*55)
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  Macro F1     : {mac_f1:.4f}  ← balanced across classes")
    print(f"  Weighted F1  : {wtd_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_enc.classes_))

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=label_enc.classes_, columns=label_enc.classes_)
    print("Confusion Matrix:")
    print(cm_df.to_string())

    # Feature importance top 10
    importances = model.feature_importances_
    feat_imp    = pd.Series(importances, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nTop 10 Features:")
    print(feat_imp.head(10).to_string())
    print("═"*55 + "\n")
    return acc, mac_f1


# ─── 6. Save artifacts ────────────────────────────────────────────────────────
def save_all(model, label_enc, explainer):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model,       MODEL_PATH,    compress=3)
    joblib.dump(label_enc,   ENCODER_PATH,  compress=3)
    joblib.dump(FEATURE_COLS, FEATURES_PATH, compress=3)
    joblib.dump(explainer,   SHAP_EXPLAINER, compress=3)
    print(f"[Save] Model      → {MODEL_PATH}")
    print(f"[Save] Encoder    → {ENCODER_PATH}")
    print(f"[Save] Features   → {FEATURES_PATH}")
    print(f"[Save] SHAP       → {SHAP_EXPLAINER}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "═"*55)
    print("  ACCIDENT RISK PREDICTOR v2 — TRAINING")
    print("═"*55 + "\n")

    df              = load_data()
    X, y, label_enc = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[Split] Train={len(X_train):,}  Test={len(X_test):,}")

    model     = train(X_train, y_train, n_classes=len(label_enc.classes_))
    acc, mac_f1 = evaluate(model, X_test, y_test, label_enc)

    # Build SHAP on a random sample for speed
    sample_idx = np.random.choice(len(X_train), min(2000, len(X_train)), replace=False)
    explainer  = build_shap_explainer(model, X_train[sample_idx])

    save_all(model, label_enc, explainer)
    print(f"✅  Training complete — Accuracy={acc:.4f}  Macro-F1={mac_f1:.4f}\n")


if __name__ == "__main__":
    main()