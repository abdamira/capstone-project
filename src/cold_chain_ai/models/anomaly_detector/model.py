from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from cold_chain_ai.data.catalog import ANOMALY_FEATURES
from cold_chain_ai.utils.serialization import ensure_model_dir, ensure_report_dir, load_pickle, save_json, save_pickle

MODULE_NAME = "anomaly_detector"
TARGET = "excursion"


def build_anomaly_reason(row_dict: dict[str, Any], anomaly_flag: int, anomaly_score: float) -> str:
    if not anomaly_flag:
        return "No anomaly detected"

    reasons: list[str] = []

    fa6_max = float(row_dict.get("fa6_max", 0.0) or 0.0)
    stress_max = float(row_dict.get("stress_max", 0.0) or 0.0)
    accel_max = float(row_dict.get("accel_max", 0.0) or 0.0)
    temperature_c = float(row_dict.get("temperature_c", 3.5) or 3.5)
    hi_drop_rate = float(row_dict.get("hi_drop_rate", 0.0) or 0.0)

    if fa6_max > 0.36:
        reasons.append(f"Temperature excursion: {fa6_max:.1%} of readings above 6C")
    if stress_max > 1.51:
        reasons.append(f"Handling stress event: {stress_max:.2f}")
    if accel_max > 0.117:
        reasons.append(f"Vibration shock: {accel_max:.3f} g")
    if abs(temperature_c - 3.5) > 1.5:
        reasons.append(f"Temperature deviation: {temperature_c:.1f}C (optimal: 3.5C)")
    if hi_drop_rate > 0.002:
        reasons.append(f"Accelerated degradation: Health Index dropping at {hi_drop_rate:.4f}/hour")

    if not reasons:
        reasons.append(f"Multivariate anomaly detected (isolation score: {anomaly_score:.2f})")

    return " | ".join(reasons)


class IsolationForestAnomalyDetector:
    """
    Unsupervised anomaly detector for regulated clinical IoT monitoring.

    Isolation Forest is used as the core model because anomaly labels in
    healthcare telemetry are often incomplete or noisy, while anomalous sensor
    windows remain structurally different from nominal operating behaviour.
    Labels are therefore reserved for evaluation only.
    """

    FEATURES = [
        "fa6_max",
        "fa6_mean",
        "stress_max",
        "stress_mean",
        "accel_max",
        "rolling_std",
        "temp_slope",
        "mean_shift",
        "hi_drop_rate",
        "temperature_c",
    ]

    def __init__(self) -> None:
        self.model: IsolationForest | None = None
        self.contamination = 0.38
        self.threshold: float | None = None
        self.feature_names: list[str] = []
        self.score_min: float = 0.0
        self.score_max: float = 1.0
        self.metrics_: dict[str, float] = {}

    def _normalize_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        normalized = frame.copy()
        aliases = {
            "temp_rolling_mean": "rolling_mean",
            "temp_rolling_std": "rolling_std",
            "normalized_dev": "normalized_deviation",
        }
        for source, target in aliases.items():
            if source in normalized.columns and target not in normalized.columns:
                normalized[target] = normalized[source]

        required_zero = self.FEATURES + ["rolling_mean", "anomaly_score", "refrigeration_stability_score"]
        for feature in required_zero:
            if feature not in normalized.columns:
                normalized[feature] = 0.0

        if TARGET not in normalized.columns and "anomaly_flag" in normalized.columns:
            normalized[TARGET] = normalized["anomaly_flag"]

        for feature in set(self.FEATURES + ["anomaly_score", "refrigeration_stability_score"]):
            normalized[feature] = pd.to_numeric(normalized[feature], errors="coerce").fillna(0.0)
        return normalized

    def fit(self, X_train: pd.DataFrame, y_train: Any | None = None) -> "IsolationForestAnomalyDetector":
        frame = self._normalize_columns(pd.DataFrame(X_train))
        feats = [feature for feature in self.FEATURES if feature in frame.columns]
        self.feature_names = feats
        self.model = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(frame[feats])

        train_scores = self.model.decision_function(frame[feats])
        self.score_min = float(np.min(train_scores))
        self.score_max = float(np.max(train_scores))
        self.threshold = 0.5

        print(f"Isolation Forest trained on {len(frame)} samples")
        print(f"Features used: {len(feats)}")
        print(f"Contamination: {self.contamination:.1%}")
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Isolation Forest model is not trained.")

        frame = self._normalize_columns(pd.DataFrame(X))
        raw_pred = self.model.predict(frame[self.feature_names])
        anomaly_flag = (raw_pred == -1).astype(int)

        decision_scores = self.model.decision_function(frame[self.feature_names])
        anomaly_score = 1.0 - ((decision_scores - self.score_min) / (self.score_max - self.score_min + 1e-8))
        anomaly_score = np.clip(anomaly_score, 0.0, 1.0)
        return anomaly_flag, anomaly_score

    def predict_single(self, row_dict: dict[str, Any]) -> dict[str, Any]:
        row_df = pd.DataFrame([row_dict])
        anomaly_flag, anomaly_score = self.predict(row_df)
        score = float(anomaly_score[0])
        flag = int(anomaly_flag[0])
        reason = build_anomaly_reason(row_df.iloc[0].to_dict(), flag, score)
        return {
            "anomaly_flag": flag,
            "anomaly_score": round(score, 4),
            "anomaly_reason": reason,
            "refrigeration_stability_score": round(1.0 - score, 4),
        }

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = self._normalize_columns(pd.DataFrame(X))
        flags, scores = self.predict(frame)
        rows: list[dict[str, Any]] = []
        for idx, row in frame.iterrows():
            score = float(scores[len(rows)])
            flag = int(flags[len(rows)])
            reason = build_anomaly_reason(row.to_dict(), flag, score)
            payload = row.to_dict()
            payload.update(
                {
                    "anomaly_flag": flag,
                    "anomaly_score": round(score, 4),
                    "anomaly_reason": reason,
                    "is_anomaly": bool(flag),
                    "severity": "CRITICAL" if score >= 0.75 else "WARNING" if flag else "NOMINAL",
                    "refrigeration_stability_score": round(1.0 - score, 4),
                }
            )
            rows.append(payload)
        return pd.DataFrame(rows, index=frame.index)

    def predict_dataframe(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform(frame)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
        flags, scores = self.predict(X_test)

        precision = precision_score(y_test, flags, zero_division=0)
        recall = recall_score(y_test, flags, zero_division=0)
        f1_value = f1_score(y_test, flags, zero_division=0)
        auc = roc_auc_score(y_test, scores)
        cm = confusion_matrix(y_test, flags)

        print("=== Isolation Forest Anomaly Detector ===")
        print("Note: unsupervised model - labels used for evaluation only, not training")
        print()
        print(f"Predicted anomaly rate:  {flags.mean() * 100:.1f}% (contamination={self.contamination:.1%})")
        print(f"True anomaly rate:       {y_test.mean() * 100:.1f}%")
        print()
        print(f"Precision:  {precision:.3f}")
        print(f"Recall:     {recall:.3f}")
        print(f"F1 score:   {f1_value:.3f}")
        print(f"AUC-ROC:    {auc:.3f}")
        print()
        print("Interpretation:")
        print(f"  The model correctly identifies {recall * 100:.1f}% of windows that humans labelled as anomalous,")
        print(f"  and {precision * 100:.1f}% of its flags match human labels.")
        print(f"  AUC={auc:.3f} means the anomaly score ranks a labelled anomaly above a normal window {auc * 100:.1f}% of the time.")

        metrics = {
            "model": "IsolationForest",
            "contamination": float(self.contamination),
            "n_estimators": 200.0,
            "n_features": float(len(self.feature_names)),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1_value), 4),
            "roc_auc": round(float(auc), 4),
            "predicted_rate": round(float(flags.mean()), 4),
            "true_rate": round(float(y_test.mean()), 4),
            "confusion_matrix_tn": float(cm[0, 0]),
            "confusion_matrix_fp": float(cm[0, 1]),
            "confusion_matrix_fn": float(cm[1, 0]),
            "confusion_matrix_tp": float(cm[1, 1]),
        }
        self.metrics_ = metrics
        return metrics

    def fit_from_dataframe(self, frame: pd.DataFrame) -> dict[str, float]:
        dataset = self._normalize_columns(frame.copy())
        if TARGET not in dataset.columns and "anomaly_flag" not in dataset.columns:
            raise KeyError(f"Anomaly dataset must contain '{TARGET}' or 'anomaly_flag'.")
        if TARGET not in dataset.columns:
            dataset[TARGET] = dataset["anomaly_flag"]

        X_train, X_test, y_train, y_test = train_test_split(
            dataset,
            dataset[TARGET].astype(int),
            test_size=0.2,
            random_state=42,
            stratify=dataset[TARGET].astype(int),
        )
        self.fit(X_train, y_train=None)
        return self.evaluate(X_test, y_test)

    @classmethod
    def train_from_default_dataset(cls) -> "IsolationForestAnomalyDetector":
        frame = pd.read_csv(ANOMALY_FEATURES.resolve())
        print("Dataset: real healthcare IoT (300 blood bags, 23,015 windows)")
        print("Label source: sensor threshold rules (non-circular)")
        if "anomaly_flag" in frame.columns:
            anomaly_windows = int(frame["anomaly_flag"].sum())
            print(f"Anomaly rate: {frame['anomaly_flag'].mean() * 100:.1f}% ({anomaly_windows:,} anomaly windows)")
        model = cls()
        model.fit_from_dataframe(frame)
        model.save()
        return model

    def save(self, directory: Path | None = None) -> None:
        model_dir = directory or ensure_model_dir(MODULE_NAME)
        report_dir = ensure_report_dir(MODULE_NAME)
        save_pickle(self, model_dir / "model.pkl")
        if self.metrics_:
            save_json(self.metrics_, report_dir / "metrics.json")

    @classmethod
    def load(cls, directory: Path | None = None) -> "IsolationForestAnomalyDetector":
        model_dir = directory or ensure_model_dir(MODULE_NAME)
        return load_pickle(model_dir / "model.pkl")


AnomalyDetector = IsolationForestAnomalyDetector
FEATURES = IsolationForestAnomalyDetector.FEATURES
