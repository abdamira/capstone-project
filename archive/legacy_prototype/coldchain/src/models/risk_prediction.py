"""
risk_prediction.py
------------------
Module 1 — Shipment Risk Prediction

Trains an ensemble of LightGBM + XGBoost + Random Forest to predict
the probability that a shipment will fail (sample spoilage).

Outputs:
    data/models/risk_model.pkl      — trained voting ensemble
    data/models/risk_scaler.pkl     — feature scaler
    data/models/risk_report.txt     — evaluation report
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
import xgboost as xgb
import matplotlib.pyplot as plt

DATA_DIR   = Path(__file__).parent.parent.parent / "data"
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "distance_km", "flight_connections", "planned_duration_h", "actual_duration_h",
    "delay_h", "pkg_enc", "sample_enc", "origin_enc", "dest_enc",
    "weather_risk", "severe_weather", "customs_risk", "airline_reliability",
    "month", "temp_mean", "temp_std", "temp_range", "excursion_rate",
]
TARGET = "spoiled"


def load_features() -> pd.DataFrame:
    path = DATA_DIR / "features_risk.csv"
    if not path.exists():
        raise FileNotFoundError(
            "features_risk.csv not found. Run preprocess.py first."
        )
    return pd.read_csv(path)


def build_models():
    """Instantiate the three base classifiers."""
    lgbm_clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=40,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=2,   # handle class imbalance
        random_state=42,
        verbose=-1,
    )

    xgb_clf = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=2,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )

    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    return lgbm_clf, xgb_clf, rf_clf


def train():
    print("Loading features...")
    df = load_features()

    # Drop rows with missing features
    df = df.dropna(subset=FEATURES + [TARGET])
    print(f"  Samples: {len(df):,}  |  Spoilage rate: {df[TARGET].mean():.1%}")

    X = df[FEATURES].values
    y = df[TARGET].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, MODELS_DIR / "risk_scaler.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Building ensemble...")
    lgbm_clf, xgb_clf, rf_clf = build_models()

    ensemble = VotingClassifier(
        estimators=[
            ("lgbm", lgbm_clf),
            ("xgb",  xgb_clf),
            ("rf",   rf_clf),
        ],
        voting="soft",      # use predicted probabilities
        weights=[2, 2, 1],  # trust LGBM and XGB more
    )

    print("Training ensemble (this may take a minute)...")
    ensemble.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────────────────────────
    y_pred      = ensemble.predict(X_test)
    y_proba     = ensemble.predict_proba(X_test)[:, 1]
    auc         = roc_auc_score(y_test, y_proba)

    print(f"\n  ROC-AUC : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["intact", "spoiled"]))

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = cross_val_score(ensemble, X_scaled, y, cv=cv, scoring="roc_auc")
    print(f"  CV ROC-AUC: {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}")

    # Save model
    joblib.dump(ensemble, MODELS_DIR / "risk_model.pkl")
    print(f"\n  ✓ Model saved → data/models/risk_model.pkl")

    # Save report
    report = classification_report(y_test, y_pred, target_names=["intact", "spoiled"])
    report_txt = (
        f"Risk Prediction Model — Evaluation Report\n"
        f"==========================================\n"
        f"ROC-AUC      : {auc:.4f}\n"
        f"CV ROC-AUC   : {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}\n\n"
        f"{report}"
    )
    (MODELS_DIR / "risk_report.txt").write_text(report_txt)

    # ── Feature importance (LGBM) ─────────────────────────────────
    lgbm_fitted = ensemble.estimators_[0]
    importance  = pd.Series(lgbm_fitted.feature_importances_, index=FEATURES)
    importance  = importance.sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    importance.plot(kind="barh", color="#028090")
    plt.title("Feature Importance — LightGBM (Risk Model)", fontsize=12)
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "risk_feature_importance.png", dpi=120)
    plt.close()
    print("  ✓ Feature importance plot saved")

    return ensemble, scaler


def predict(shipment_features: dict, model=None, scaler=None):
    """
    Inference function — takes a dict of feature values and returns
    risk score + risk level.
    """
    if model is None:
        model  = joblib.load(MODELS_DIR / "risk_model.pkl")
    if scaler is None:
        scaler = joblib.load(MODELS_DIR / "risk_scaler.pkl")

    X = pd.DataFrame([shipment_features])[FEATURES].values
    X_scaled    = scaler.transform(X)
    risk_score  = model.predict_proba(X_scaled)[0, 1]

    if risk_score >= 0.70:
        risk_level = "HIGH"
    elif risk_score >= 0.40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {"risk_score": round(risk_score, 3), "risk_level": risk_level}


if __name__ == "__main__":
    train()
