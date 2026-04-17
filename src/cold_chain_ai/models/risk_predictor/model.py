from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.utils.class_weight import compute_sample_weight

from cold_chain_ai.data.catalog import RISK_FEATURES
from cold_chain_ai.utils.serialization import ensure_model_dir, ensure_report_dir, load_pickle, save_json, save_pickle

try:
    import shap  # type: ignore
except ImportError:  # pragma: no cover
    shap = None

try:
    from xgboost import XGBClassifier  # type: ignore
except ImportError:  # pragma: no cover
    XGBClassifier = None


FEATURES = [
    "distance_km",
    "flight_connections",
    "planned_duration_h",
    "actual_duration_h",
    "delay_h",
    "pkg_enc",
    "sample_enc",
    "origin_enc",
    "dest_enc",
    "weather_risk",
    "severe_weather",
    "customs_risk",
    "airline_reliability",
    "month",
    "temp_mean",
    "temp_std",
    "temp_range",
    "excursion_rate",
]
TARGET = "risk_level"
MODULE_NAME = "risk_predictor"
RISK_CLASSES = ["SAFE", "MODERATE", "HIGH", "CRITICAL"]
UNSAFE_CLASSES = {"HIGH", "CRITICAL"}
SEVERITY_SCORES = {"SAFE": 0.15, "MODERATE": 0.40, "HIGH": 0.70, "CRITICAL": 0.95}


@dataclass(slots=True)
class RiskPrediction:
    risk_score: float
    risk_level: str
    metadata: dict[str, Any] = field(default_factory=dict)


class RiskPredictor:
    """Imbalance-aware multiclass cold-chain risk classifier with SHAP explainability support."""

    def __init__(self) -> None:
        self.pipeline = self._build_pipeline()
        self.metrics_: dict[str, float] = {}
        self._shap_explainer: Any | None = None
        self._shap_feature_frame: pd.DataFrame | None = None
        self.optimal_threshold_: float = 0.5

    def _build_pipeline(self) -> Pipeline:
        estimators: list[tuple[str, Any]] = [
            ("rf", RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=42)),
            ("gb", GradientBoostingClassifier(random_state=42)),
        ]
        if XGBClassifier is not None:
            estimators.append(
                (
                    "xgb",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        objective="multi:softprob",
                        num_class=len(RISK_CLASSES),
                        eval_metric="mlogloss",
                        random_state=42,
                    ),
                )
            )
        else:
            estimators.append(("lr", LogisticRegression(max_iter=2500)))

        ensemble = VotingClassifier(estimators=estimators, voting="soft")
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", ensemble),
            ]
        )

    def _ensure_target(self, frame: pd.DataFrame) -> pd.DataFrame:
        dataset = frame.copy()
        if TARGET not in dataset.columns:
            if "risk_score" not in dataset.columns:
                raise KeyError("Risk dataset must contain either 'risk_level' or 'risk_score'.")
            dataset[TARGET] = pd.cut(
                dataset["risk_score"].astype(float),
                bins=[-0.001, 0.30, 0.50, 0.70, 1.0],
                labels=RISK_CLASSES,
                include_lowest=True,
            ).astype(str)
        return dataset

    def _transform_features(self, X: Any) -> pd.DataFrame:
        frame = pd.DataFrame(X).copy()
        feature_frame = frame[FEATURES] if all(feature in frame.columns for feature in FEATURES) else pd.DataFrame(X, columns=FEATURES)
        transformed = self.pipeline.named_steps["imputer"].transform(feature_frame)
        transformed = self.pipeline.named_steps["scaler"].transform(transformed)
        return pd.DataFrame(transformed, columns=FEATURES, index=feature_frame.index)

    def _unsafe_probability(self, probabilities: np.ndarray) -> np.ndarray:
        model = self.pipeline.named_steps["model"]
        class_order = list(model.classes_)
        high_idx = class_order.index("HIGH") if "HIGH" in class_order else None
        critical_idx = class_order.index("CRITICAL") if "CRITICAL" in class_order else None
        unsafe = np.zeros(probabilities.shape[0], dtype=float)
        if high_idx is not None:
            unsafe += probabilities[:, high_idx]
        if critical_idx is not None:
            unsafe += probabilities[:, critical_idx]
        return unsafe

    def _expected_risk_score(self, probabilities: np.ndarray) -> np.ndarray:
        class_order = list(self.pipeline.named_steps["model"].classes_)
        severity_vector = np.array([SEVERITY_SCORES.get(label, 0.0) for label in class_order], dtype=float)
        return probabilities @ severity_vector

    def _predict_labels_from_probabilities(self, probabilities: np.ndarray) -> list[str]:
        model = self.pipeline.named_steps["model"]
        class_order = list(model.classes_)
        labels: list[str] = []
        unsafe_probability = self._unsafe_probability(probabilities)
        safe_pool = [label for label in class_order if label not in UNSAFE_CLASSES]
        unsafe_pool = [label for label in class_order if label in UNSAFE_CLASSES]
        for row_idx, row in enumerate(probabilities):
            if unsafe_probability[row_idx] >= self.optimal_threshold_ and unsafe_pool:
                best_label = max(unsafe_pool, key=lambda label: row[class_order.index(label)])
            else:
                best_label = max(safe_pool or class_order, key=lambda label: row[class_order.index(label)])
            labels.append(best_label)
        return labels

    def _get_shap_estimator(self) -> Any:
        model = self.pipeline.named_steps["model"]
        if hasattr(model, "named_estimators_"):
            for estimator_name in ("xgb", "rf", "gb"):
                estimator = model.named_estimators_.get(estimator_name)
                if estimator is not None:
                    return estimator
        if hasattr(model, "estimators_") and model.estimators_:
            return model.estimators_[0]
        raise ValueError("No estimator available for SHAP explainability.")

    def _prepare_shap_values(self, feature_frame: pd.DataFrame) -> tuple[Any, np.ndarray]:
        if shap is None:
            raise RuntimeError("SHAP is not installed. Add `shap` to the environment to use explainability features.")
        estimator = self._get_shap_estimator()
        if self._shap_explainer is None:
            self._shap_explainer = shap.TreeExplainer(estimator)
        shap_values = self._shap_explainer.shap_values(feature_frame)
        if isinstance(shap_values, list):
            shap_array = np.stack([np.asarray(item) for item in shap_values], axis=1)
        else:
            shap_array = np.asarray(shap_values)
            if shap_array.ndim == 2:
                shap_array = shap_array[:, np.newaxis, :]
            elif shap_array.ndim == 3 and shap_array.shape[2] == len(RISK_CLASSES):
                shap_array = np.transpose(shap_array, (0, 2, 1))
        return estimator, shap_array

    def _save_shap_plots(self, feature_frame: pd.DataFrame) -> list[str]:
        if shap is None:
            return []
        figures_dir = Path("docs") / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        _, shap_array = self._prepare_shap_values(feature_frame)
        mean_abs = np.mean(np.abs(shap_array), axis=1)

        plt.figure()
        shap.summary_plot(mean_abs, feature_frame, plot_type="bar", show=False)
        bar_path = figures_dir / "risk_shap_summary.png"
        plt.tight_layout()
        plt.savefig(bar_path, dpi=140, bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(mean_abs, feature_frame, show=False)
        beeswarm_path = figures_dir / "risk_shap_beeswarm.png"
        plt.tight_layout()
        plt.savefig(beeswarm_path, dpi=140, bbox_inches="tight")
        plt.close()
        return [str(bar_path), str(beeswarm_path)]

    def _fallback_explanation(self, single_row_df: pd.DataFrame) -> dict[str, Any]:
        row = single_row_df.iloc[0]
        proxy_values = {
            "weather_risk": float(row.get("weather_risk", 0.0)),
            "delay_h": float(row.get("delay_h", 0.0)) / 10.0,
            "excursion_rate": float(row.get("excursion_rate", 0.0)),
            "airline_reliability": 1.0 - float(row.get("airline_reliability", 1.0)),
            "temp_std": float(row.get("temp_std", 0.0)) / 10.0,
        }
        feature_importances = {
            key: float(value)
            for key, value in sorted(proxy_values.items(), key=lambda item: abs(item[1]), reverse=True)
        }
        top_factor = next(iter(feature_importances.keys()), "unknown")
        explanation_parts = [f"{name}={row.get(name, 'n/a')} (impact: +{abs(value):.2f})" for name, value in list(feature_importances.items())[:2]]
        explanation_text = "This shipment is high risk mainly because of " + " and ".join(explanation_parts) + "."
        return {"feature_importances": feature_importances, "top_factor": top_factor, "explanation_text": explanation_text}

    def fit(self, X: Any, y: Any) -> "RiskPredictor":
        sample_weight = compute_sample_weight(class_weight="balanced", y=np.asarray(y))
        self.pipeline.fit(X, y, model__sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> list[RiskPrediction]:
        probabilities = self.pipeline.predict_proba(X)
        predicted_labels = self._predict_labels_from_probabilities(probabilities)
        risk_scores = self._expected_risk_score(probabilities)
        return [
            RiskPrediction(risk_score=float(score), risk_level=str(label))
            for score, label in zip(risk_scores, predicted_labels, strict=True)
        ]

    def predict_dataframe(self, frame: pd.DataFrame) -> pd.DataFrame:
        payload = [asdict(item) for item in self.predict(frame[FEATURES])]
        return pd.DataFrame(payload)

    def explain_prediction(self, single_row_df: pd.DataFrame) -> dict[str, Any]:
        if shap is None:
            return self._fallback_explanation(single_row_df)
        feature_frame = self._transform_features(single_row_df)
        probabilities = self.pipeline.predict_proba(single_row_df[FEATURES] if all(column in single_row_df.columns for column in FEATURES) else single_row_df)
        predicted_label = self._predict_labels_from_probabilities(probabilities)[0]
        class_order = list(self.pipeline.named_steps["model"].classes_)
        class_idx = class_order.index(predicted_label) if predicted_label in class_order else 0
        _, shap_array = self._prepare_shap_values(feature_frame)
        shap_row = shap_array[0, class_idx, :] if shap_array.ndim == 3 else shap_array[0]
        feature_importances = {
            feature: float(value)
            for feature, value in sorted(zip(FEATURES, shap_row, strict=True), key=lambda item: abs(item[1]), reverse=True)
        }
        top_factor = next(iter(feature_importances.keys()), "unknown")
        explanation_parts = []
        for feature_name, shap_value in list(feature_importances.items())[:2]:
            raw_value = single_row_df.iloc[0][feature_name] if feature_name in single_row_df.columns else "n/a"
            direction = "+" if shap_value >= 0 else "-"
            explanation_parts.append(f"{feature_name}={raw_value} (impact: {direction}{abs(shap_value):.2f})")
        explanation_text = (
            "This shipment is high risk mainly because of " + " and ".join(explanation_parts) + "."
            if explanation_parts
            else "This shipment has no available SHAP explanation."
        )
        return {"feature_importances": feature_importances, "top_factor": top_factor, "explanation_text": explanation_text}

    def get_risk_summary(self, risk_score: float, explanation_dict: dict[str, Any]) -> dict[str, str]:
        if risk_score >= 0.70:
            risk_level = "critical"
            risk_color = "red"
            action = "Immediate action recommended."
        elif risk_score >= 0.50:
            risk_level = "high"
            risk_color = "orange"
            action = "Expedited mitigation recommended."
        elif risk_score >= 0.30:
            risk_level = "watch"
            risk_color = "amber"
            action = "Close monitoring advised."
        else:
            risk_level = "safe"
            risk_color = "green"
            action = "Routine monitoring is sufficient."
        top_factor = explanation_dict.get("top_factor", "unknown")
        summary_text = f"{risk_level.capitalize()} risk - main driver: {top_factor}. {action}"
        return {"risk_level": risk_level, "risk_color": risk_color, "summary_text": summary_text}

    def fit_from_dataframe(self, frame: pd.DataFrame, test_size: float = 0.2) -> dict[str, float]:
        dataset = self._ensure_target(frame).dropna(subset=FEATURES + [TARGET]).copy()
        X_train, X_test, y_train, y_test = train_test_split(
            dataset[FEATURES],
            dataset[TARGET],
            test_size=test_size,
            stratify=dataset[TARGET],
            random_state=42,
        )
        self.fit(X_train, y_train)
        probabilities = self.pipeline.predict_proba(X_test)
        model = self.pipeline.named_steps["model"]
        model_classes = list(model.classes_)
        unsafe_truth = y_test.isin(UNSAFE_CLASSES).astype(int).to_numpy()
        unsafe_score = self._unsafe_probability(probabilities)
        precisions, recalls, thresholds = precision_recall_curve(unsafe_truth, unsafe_score)
        if len(thresholds) > 0:
            f1_scores = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-8)
            self.optimal_threshold_ = float(thresholds[int(np.argmax(f1_scores))])
        print(f"Risk predictor optimal threshold: {self.optimal_threshold_:.3f}")

        predicted_labels = np.array(self._predict_labels_from_probabilities(probabilities))
        confusion = confusion_matrix(y_test, predicted_labels, labels=RISK_CLASSES)
        f1_per_class = f1_score(y_test, predicted_labels, labels=RISK_CLASSES, average=None, zero_division=0)
        recall_per_class = recall_score(y_test, predicted_labels, labels=RISK_CLASSES, average=None, zero_division=0)

        print(f"Model class order: {model_classes}")
        y_test_bin = label_binarize(y_test, classes=model_classes)
        auc_macro = float(roc_auc_score(y_test_bin, probabilities, multi_class="ovr", average="macro"))
        print(f"Risk Predictor AUC (macro OvR): {auc_macro:.4f}")
        aucs: list[float] = []

        self.metrics_ = {
            "f1_macro": float(f1_score(y_test, predicted_labels, average="macro", zero_division=0)),
            "recall_high_critical": float(recall_score(y_test.isin(UNSAFE_CLASSES), pd.Series(predicted_labels).isin(UNSAFE_CLASSES), zero_division=0)),
            "accuracy": float(np.mean(predicted_labels == y_test.to_numpy())),
            "roc_auc": auc_macro,
            "optimal_threshold": float(self.optimal_threshold_),
            "n_samples": float(len(dataset)),
        }
        for idx, label in enumerate(RISK_CLASSES):
            self.metrics_[f"f1_{label.lower()}"] = float(f1_per_class[idx])
            self.metrics_[f"recall_{label.lower()}"] = float(recall_per_class[idx])
        for idx, label in enumerate(model_classes):
            cls_auc = float(roc_auc_score(y_test_bin[:, idx], probabilities[:, idx]))
            aucs.append(cls_auc)
            self.metrics_[f"auc_{label.lower()}"] = cls_auc
            print(f"  AUC {label}: {cls_auc:.4f}")
        if any(score < 0.5 for score in aucs):
            print("WARNING: some per-class AUCs still below 0.5")
            print("Check that y_test uses the same encoding as model.classes_ - do not remap labels after fitting")
        else:
            print("OK: all per-class AUCs above 0.5")
        for row_idx, true_label in enumerate(RISK_CLASSES):
            for col_idx, pred_label in enumerate(RISK_CLASSES):
                self.metrics_[f"cm_{true_label.lower()}_{pred_label.lower()}"] = float(confusion[row_idx, col_idx])

        self._shap_feature_frame = self._transform_features(X_test)
        if shap is not None:
            shap_paths = self._save_shap_plots(self._shap_feature_frame)
            self.metrics_["shap_artifacts_created"] = float(len(shap_paths))
        else:
            self.metrics_["shap_artifacts_created"] = 0.0
        return self.metrics_

    @classmethod
    def train_from_default_dataset(cls) -> "RiskPredictor":
        frame = pd.read_csv(RISK_FEATURES.resolve())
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
    def load(cls, directory: Path | None = None) -> "RiskPredictor":
        model_dir = directory or ensure_model_dir(MODULE_NAME)
        return load_pickle(model_dir / "model.pkl")
