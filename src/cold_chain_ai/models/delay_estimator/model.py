from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, precision_recall_curve, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cold_chain_ai.data.catalog import DELAY_FEATURES
from cold_chain_ai.evaluation.metrics import regression_metrics
from cold_chain_ai.utils.serialization import ensure_model_dir, ensure_report_dir, load_pickle, save_json, save_pickle

try:
    from xgboost import XGBClassifier  # type: ignore
except ImportError:  # pragma: no cover
    XGBClassifier = None

try:
    from xgboost import XGBRegressor  # type: ignore
except ImportError:  # pragma: no cover
    XGBRegressor = None


RAW_FEATURES = [
    "distance_km",
    "flight_connections",
    "planned_duration_h",
    "pkg_enc",
    "sample_enc",
    "origin_enc",
    "dest_enc",
    "weather_risk",
    "severe_weather",
    "customs_risk",
    "airline_reliability",
    "month",
]
FEATURES = RAW_FEATURES
TARGET = "delay_h"
CRITICAL_DELAY_THRESHOLD_H = 6.0
MODULE_NAME = "delay_estimator"


@dataclass(slots=True)
class DelayPrediction:
    delay_minutes: float
    delay_hours: float
    delay_probability: float
    delay_prediction: int
    metadata: dict[str, Any] = field(default_factory=dict)


def get_delay_alert(delay_hours: float, delay_probability: float) -> dict[str, str]:
    hours_int = int(delay_hours)
    minutes_int = int((delay_hours % 1) * 60)
    if delay_hours > 6 or delay_probability > 0.5:
        return {
            "level": "critical",
            "message": f"Critical delay: estimated {hours_int}h {minutes_int}min",
            "color": "red",
        }
    if 2 <= delay_hours <= 6 or 0.25 <= delay_probability <= 0.5:
        return {
            "level": "warning",
            "message": f"Delay risk: estimated {hours_int}h {minutes_int}min",
            "color": "amber",
        }
    return {
        "level": "ok",
        "message": f"On track - estimated {hours_int}h {minutes_int}min",
        "color": "green",
    }


class DelayEstimator:
    """Two-head delay model with log-scale regression and class-balanced critical-delay classification."""

    def __init__(self) -> None:
        if XGBRegressor is not None:
            regressor: Any = XGBRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                eval_metric="rmse",
                random_state=42,
            )
        else:
            regressor = GradientBoostingRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )

        self.regression_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", regressor),
            ]
        )
        self.classification_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        eval_metric="logloss",
                    )
                    if XGBClassifier is not None
                    else RandomForestClassifier(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.reference_mae_minutes_: float = 1.0
        self.metrics_: dict[str, float] = {}
        self.feature_columns_: list[str] = self._build_feature_frame(pd.DataFrame(columns=RAW_FEATURES)).columns.tolist()
        self.classification_threshold_: float = 0.5

    def _build_feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        engineered = frame.copy()
        if engineered.empty:
            for column in RAW_FEATURES:
                if column not in engineered.columns:
                    engineered[column] = pd.Series(dtype=float)

        planned_duration = engineered["planned_duration_h"].replace(0, np.nan).fillna(1.0).astype(float)
        distance = engineered["distance_km"].astype(float)
        weather = engineered["weather_risk"].astype(float)
        customs = engineered["customs_risk"].astype(float)
        connections = engineered["flight_connections"].astype(float)
        reliability = engineered["airline_reliability"].astype(float)
        month = engineered["month"].astype(float)

        engineered["distance_per_hour"] = distance / planned_duration
        engineered["route_complexity"] = connections / planned_duration
        engineered["risk_pressure"] = 0.45 * weather + 0.35 * customs + 0.20 * engineered["severe_weather"].astype(float)
        engineered["reliability_gap"] = 1.0 - reliability
        engineered["winter_peak_flag"] = month.isin([11, 12, 1, 2]).astype(int)
        engineered["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        engineered["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        engineered["distance_x_weather"] = distance * weather
        engineered["connections_x_customs"] = connections * customs

        feature_columns = RAW_FEATURES + [
            "distance_per_hour",
            "route_complexity",
            "risk_pressure",
            "reliability_gap",
            "winter_peak_flag",
            "month_sin",
            "month_cos",
            "distance_x_weather",
            "connections_x_customs",
        ]
        return engineered[feature_columns]

    def fit(self, X: Any, y: Any) -> "DelayEstimator":
        X_frame = pd.DataFrame(X).copy()
        X_features = self._build_feature_frame(X_frame)
        self.feature_columns_ = X_features.columns.tolist()

        y_minutes = pd.Series(y).astype(float) * 60.0
        y_reg = np.log1p(y_minutes)
        y_critical = (pd.Series(y).astype(float) > CRITICAL_DELAY_THRESHOLD_H).astype(int)

        self.regression_pipeline.fit(X_features, y_reg)

        smote = SMOTE(random_state=42, k_neighbors=3, sampling_strategy=0.4)
        X_cls_resampled, y_cls_resampled = smote.fit_resample(X_features, y_critical)
        fit_kwargs: dict[str, Any] = {}
        if XGBClassifier is not None:
            n_negative = int(np.sum(y_critical == 0))
            n_positive = max(int(np.sum(y_critical == 1)), 1)
            fit_kwargs["model__scale_pos_weight"] = n_negative / n_positive
        self.classification_pipeline.fit(X_cls_resampled, y_cls_resampled, **fit_kwargs)

        in_sample_log_pred = self.regression_pipeline.predict(X_features)
        in_sample_minutes_pred = np.clip(np.expm1(in_sample_log_pred), 0.0, None)
        self.reference_mae_minutes_ = max(mean_absolute_error(y_minutes, in_sample_minutes_pred), 1e-6)
        return self

    def predict(self, X: Any) -> list[DelayPrediction]:
        X_frame = pd.DataFrame(X).copy()
        X_features = self._build_feature_frame(X_frame)
        delay_minutes_pred = np.expm1(self.regression_pipeline.predict(X_features))
        delay_minutes_pred = np.clip(delay_minutes_pred, 0.0, None)
        delay_probabilities = self.classification_pipeline.predict_proba(X_features)[:, 1]
        delay_prediction = (delay_probabilities >= self.classification_threshold_).astype(int)

        predictions: list[DelayPrediction] = []
        for delay_minutes, probability, binary_prediction in zip(delay_minutes_pred, delay_probabilities, delay_prediction):
            delay_hours = float(delay_minutes / 60.0)
            predictions.append(
                DelayPrediction(
                    delay_minutes=float(delay_minutes),
                    delay_hours=delay_hours,
                    delay_probability=float(np.clip(probability, 0.0, 1.0)),
                    delay_prediction=int(binary_prediction),
                    metadata={"alert": get_delay_alert(delay_hours, float(probability))},
                )
            )
        return predictions

    def predict_dataframe(self, frame: pd.DataFrame) -> pd.DataFrame:
        payload = [asdict(item) for item in self.predict(frame[RAW_FEATURES])]
        result = pd.DataFrame(payload)
        if "metadata" in result.columns:
            alert_payload = pd.json_normalize(result["metadata"].apply(lambda item: item.get("alert", {})))
            alert_payload = alert_payload.add_prefix("delay_alert_")
            result = pd.concat([result.drop(columns=["metadata"]), alert_payload], axis=1)
        return result

    def fit_from_dataframe(self, frame: pd.DataFrame, test_size: float = 0.2) -> dict[str, float]:
        dataset = frame.dropna(subset=[TARGET]).copy()
        y_binary = (dataset[TARGET] > CRITICAL_DELAY_THRESHOLD_H).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            dataset[RAW_FEATURES],
            dataset[TARGET],
            test_size=test_size,
            random_state=42,
            stratify=y_binary,
        )

        self.fit(X_train, y_train)

        X_test_features = self._build_feature_frame(X_test)
        log_predictions = self.regression_pipeline.predict(X_test_features)
        prediction_minutes = np.clip(np.expm1(log_predictions), 0.0, None)
        prediction_hours = prediction_minutes / 60.0
        classification_probabilities = self.classification_pipeline.predict_proba(X_test_features)[:, 1]
        y_test_binary = (y_test > CRITICAL_DELAY_THRESHOLD_H).astype(int)
        y_test_minutes = y_test.to_numpy(dtype=float) * 60.0
        y_test_log = np.log1p(y_test_minutes)
        precisions, recalls, thresholds = precision_recall_curve(y_test_binary, classification_probabilities)
        if len(thresholds) > 0:
            f1_scores = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-8)
            self.classification_threshold_ = float(thresholds[int(np.argmax(f1_scores))])
        classification_predictions = (classification_probabilities >= self.classification_threshold_).astype(int)
        print(f"Delay classifier optimal threshold: {self.classification_threshold_:.3f}")
        print("Delay hours stats:")
        print(f"  mean: {y_test.mean():.2f}")
        print(f"  std:  {y_test.std():.2f}")
        print(f"  % zeros: {(y_test < 0.1).mean() * 100:.1f}")
        print(f"  % > 6h:  {(y_test > 6).mean() * 100:.1f}")

        metrics = regression_metrics(y_test, prediction_hours)
        metrics["n_samples"] = float(len(dataset))
        metrics["mae_hours"] = float(mean_absolute_error(y_test, prediction_hours))
        metrics["r2_log"] = float(r2_score(y_test_log, log_predictions))
        metrics["r2_original"] = float(r2_score(y_test, prediction_hours))
        metrics["optimal_threshold"] = float(self.classification_threshold_)
        metrics["delay_over_6h_accuracy"] = float(np.mean(classification_predictions == y_test_binary))
        metrics["delay_over_6h_precision"] = float(
            np.sum((classification_predictions == 1) & (y_test_binary == 1)) / max(np.sum(classification_predictions == 1), 1)
        )
        metrics["delay_over_6h_recall"] = float(
            np.sum((classification_predictions == 1) & (y_test_binary == 1)) / max(np.sum(y_test_binary == 1), 1)
        )
        metrics["delay_over_6h_f1"] = float(
            2
            * metrics["delay_over_6h_precision"]
            * metrics["delay_over_6h_recall"]
            / max(metrics["delay_over_6h_precision"] + metrics["delay_over_6h_recall"], 1e-12)
        )
        metrics["mean_critical_delay_probability"] = float(np.mean(classification_probabilities))
        tp = float(np.sum((classification_predictions == 1) & (y_test_binary == 1)))
        fp = float(np.sum((classification_predictions == 1) & (y_test_binary == 0)))
        fn = float(np.sum((classification_predictions == 0) & (y_test_binary == 1)))
        tn = float(np.sum((classification_predictions == 0) & (y_test_binary == 0)))
        metrics["true_positive_rate"] = float(tp / max(tp + fn, 1.0))
        metrics["false_alarm_rate"] = float(fp / max(fp + tn, 1.0))
        if XGBClassifier is not None:
            feature_importance = pd.Series(
                self.classification_pipeline.named_steps["model"].feature_importances_,
                index=X_test_features.columns,
            ).sort_values(ascending=False)
            print("Top 10 features for delay classification:")
            print(feature_importance.head(10).to_string())
            for idx, (feature_name, value) in enumerate(feature_importance.head(10).items(), start=1):
                metrics[f"feature_importance_{idx}_{feature_name}"] = float(value)
        self.metrics_ = metrics
        return metrics

    @classmethod
    def train_from_default_dataset(cls) -> "DelayEstimator":
        frame = pd.read_csv(DELAY_FEATURES.resolve())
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
    def load(cls, directory: Path | None = None) -> "DelayEstimator":
        model_dir = directory or ensure_model_dir(MODULE_NAME)
        return load_pickle(model_dir / "model.pkl")
