"""
delay_prediction.py
-------------------
Module 2 — Multimodal Delay Prediction

Predicts expected delay duration (hours) using a LightGBM regression model.
Also estimates P(delay > 6h) via thresholding.

Outputs:
    data/models/delay_model.pkl
    data/models/delay_scaler.pkl
    data/models/delay_report.txt
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import matplotlib.pyplot as plt

DATA_DIR   = Path(__file__).parent.parent.parent / "data"
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "distance_km", "flight_connections", "planned_duration_h",
    "pkg_enc", "sample_enc", "origin_enc", "dest_enc",
    "weather_risk", "severe_weather", "customs_risk",
    "airline_reliability", "month",
]
TARGET = "delay_h"


def load_features() -> pd.DataFrame:
    path = DATA_DIR / "features_delay.csv"
    if not path.exists():
        raise FileNotFoundError("features_delay.csv not found. Run preprocess.py first.")
    return pd.read_csv(path)


def train():
    print("Loading delay features...")
    df = load_features().dropna(subset=FEATURES + [TARGET])
    print(f"  Samples: {len(df):,}  |  Avg delay: {df[TARGET].mean():.2f}h")

    X = df[FEATURES].values
    y = df[TARGET].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, MODELS_DIR / "delay_scaler.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.04,
        max_depth=7,
        num_leaves=50,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        verbose=-1,
    )

    print("Training delay model...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(False)],
    )

    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 0, None)   # delays can't be negative

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"\n  MAE  : {mae:.3f}h")
    print(f"  RMSE : {rmse:.3f}h")
    print(f"  R²   : {r2:.4f}")

    # P(delay > 6h) accuracy using threshold
    threshold = 6.0
    p_over6_actual = (y_test > threshold).astype(int)
    p_over6_pred   = (y_pred > threshold).astype(int)
    acc_over6 = (p_over6_actual == p_over6_pred).mean()
    print(f"  P(>6h) accuracy: {acc_over6:.1%}")

    joblib.dump(model, MODELS_DIR / "delay_model.pkl")
    print(f"\n  ✓ Model saved → data/models/delay_model.pkl")

    # Save report
    report = (
        f"Delay Prediction Model — Evaluation Report\n"
        f"==========================================\n"
        f"MAE         : {mae:.3f} hours\n"
        f"RMSE        : {rmse:.3f} hours\n"
        f"R²          : {r2:.4f}\n"
        f"P(>6h) acc  : {acc_over6:.1%}\n"
    )
    (MODELS_DIR / "delay_report.txt").write_text(report)

    # Feature importance plot
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    importance.plot(kind="barh", color="#F4A261")
    plt.title("Feature Importance — LightGBM (Delay Model)", fontsize=12)
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "delay_feature_importance.png", dpi=120)
    plt.close()

    return model, scaler


def predict(shipment_features: dict, model=None, scaler=None):
    """
    Returns expected delay in hours + probability of delay exceeding 6h.
    """
    if model is None:
        model  = joblib.load(MODELS_DIR / "delay_model.pkl")
    if scaler is None:
        scaler = joblib.load(MODELS_DIR / "delay_scaler.pkl")

    X = pd.DataFrame([shipment_features])[FEATURES].values
    X_scaled      = scaler.transform(X)
    expected_delay = float(np.clip(model.predict(X_scaled)[0], 0, None))

    # Simple heuristic for P(delay > 6h) using model confidence
    p_over6h = float(np.clip((expected_delay - 3) / 10, 0, 1))

    return {
        "expected_delay_h": round(expected_delay, 2),
        "p_delay_over_6h":  round(p_over6h, 3),
    }


if __name__ == "__main__":
    train()
