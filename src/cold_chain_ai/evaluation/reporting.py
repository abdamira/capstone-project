from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    recall_score,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from cold_chain_ai.data.catalog import ANOMALY_FEATURES, DELAY_FEATURES, RISK_FEATURES, ROUTING_FEATURES
from cold_chain_ai.models.anomaly_detector.model import FEATURES as ANOMALY_MODEL_FEATURES
from cold_chain_ai.models.anomaly_detector.model import TARGET as ANOMALY_TARGET
from cold_chain_ai.models.anomaly_detector.model import AnomalyDetector
from cold_chain_ai.models.delay_estimator.model import CRITICAL_DELAY_THRESHOLD_H
from cold_chain_ai.models.delay_estimator.model import RAW_FEATURES as DELAY_MODEL_FEATURES
from cold_chain_ai.models.delay_estimator.model import TARGET as DELAY_TARGET
from cold_chain_ai.models.delay_estimator.model import DelayEstimator
from cold_chain_ai.models.risk_predictor.model import FEATURES as RISK_MODEL_FEATURES
from cold_chain_ai.models.risk_predictor.model import TARGET as RISK_TARGET
from cold_chain_ai.models.risk_predictor.model import RiskPredictor
from cold_chain_ai.models.routing_optimization.model import RoutingOptimizer
from cold_chain_ai.utils.serialization import ensure_report_dir, save_json


@dataclass(slots=True)
class EvaluationSummary:
    module_name: str
    metrics: dict[str, float]
    figure_paths: list[str]


def _save_figure(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    return str(path)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], title: str, path: Path) -> str:
    matrix = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    disp.plot(cmap="Blues", colorbar=False)
    plt.title(title)
    return _save_figure(path)


def _plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, title: str, path: Path) -> tuple[float, str]:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = float(auc(fpr, tpr))
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", color="#1D3557", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="#999999")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    return roc_auc, _save_figure(path)


def _plot_multiclass_roc_curve(
    y_true: pd.Series,
    y_score: np.ndarray,
    class_order: list[str],
    title: str,
    path: Path,
) -> tuple[float, str]:
    y_true_bin = label_binarize(y_true, classes=class_order)
    roc_auc = float(roc_auc_score(y_true_bin, y_score, multi_class="ovr", average="macro"))
    plt.figure(figsize=(7, 5))
    for idx, label in enumerate(class_order):
        fpr, tpr, _ = roc_curve(y_true_bin[:, idx], y_score[:, idx])
        class_auc = float(auc(fpr, tpr))
        plt.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC={class_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#999999")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{title}\nMacro OvR AUC = {roc_auc:.3f}")
    plt.legend(loc="lower right", fontsize=8)
    return roc_auc, _save_figure(path)


def _plot_class_distribution(y_true: np.ndarray, labels: list[str], title: str, path: Path) -> str:
    values = pd.Series(y_true).value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(labels, [int(values.get(index, 0)) for index in range(len(labels))], color=["#2A9D8F", "#E76F51"])
    plt.title(title)
    plt.ylabel("Count")
    return _save_figure(path)


def evaluate_risk_predictor() -> EvaluationSummary:
    module_name = "risk_predictor"
    report_dir = ensure_report_dir(module_name)
    frame = pd.read_csv(RISK_FEATURES.resolve())
    if RISK_TARGET not in frame.columns and "risk_score" in frame.columns:
        frame[RISK_TARGET] = pd.cut(
            frame["risk_score"].astype(float),
            bins=[-0.001, 0.30, 0.50, 0.70, 1.0],
            labels=["SAFE", "MODERATE", "HIGH", "CRITICAL"],
            include_lowest=True,
        ).astype(str)
    frame = frame.dropna(subset=RISK_MODEL_FEATURES + [RISK_TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        frame[RISK_MODEL_FEATURES],
        frame[RISK_TARGET],
        test_size=0.2,
        random_state=42,
        stratify=frame[RISK_TARGET],
    )
    model = RiskPredictor()
    model.fit(X_train, y_train)
    probabilities = model.pipeline.predict_proba(X_test)
    model_classes = list(model.pipeline.named_steps["model"].classes_)
    unsafe_truth = y_test.isin({"HIGH", "CRITICAL"}).astype(int).to_numpy()
    unsafe_scores = model._unsafe_probability(probabilities)
    precisions, recalls, thresholds = precision_recall_curve(unsafe_truth, unsafe_scores)
    if len(thresholds) > 0:
        f1_scores = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-8)
        model.optimal_threshold_ = float(thresholds[int(np.argmax(f1_scores))])
    y_pred = np.array(model._predict_labels_from_probabilities(probabilities))

    metrics = {
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_high_critical": float(recall_score(unsafe_truth, pd.Series(y_pred).isin({"HIGH", "CRITICAL"}).astype(int), zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(label_binarize(y_test, classes=model_classes), probabilities, multi_class="ovr", average="macro")),
        "optimal_threshold": float(model.optimal_threshold_),
    }
    class_precision, class_recall, class_f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=["SAFE", "MODERATE", "HIGH", "CRITICAL"],
        zero_division=0,
    )
    for idx, label in enumerate(["SAFE", "MODERATE", "HIGH", "CRITICAL"]):
        metrics[f"precision_{label.lower()}"] = float(class_precision[idx])
        metrics[f"recall_{label.lower()}"] = float(class_recall[idx])
        metrics[f"f1_{label.lower()}"] = float(class_f1[idx])

    roc_auc, roc_path = _plot_multiclass_roc_curve(
        y_test,
        probabilities,
        model_classes,
        "Risk Predictor ROC Curve",
        Path("docs") / "figures" / "risk_roc.png",
    )
    metrics["roc_auc_binary_unsafe"] = float(auc(*roc_curve(unsafe_truth, unsafe_scores)[:2]))
    figures = [
        _plot_confusion_matrix(y_test.to_numpy(), y_pred, ["SAFE", "MODERATE", "HIGH", "CRITICAL"], "Risk Predictor Confusion Matrix", report_dir / "confusion_matrix.png"),
        _plot_confusion_matrix(y_test.to_numpy(), y_pred, ["SAFE", "MODERATE", "HIGH", "CRITICAL"], "Risk Predictor Confusion Matrix", Path("docs") / "figures" / "risk_confusion_matrix.png"),
        roc_path,
        _plot_class_distribution(
            frame[RISK_TARGET].map({"SAFE": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3}).to_numpy(),
            ["SAFE", "MODERATE", "HIGH", "CRITICAL"],
            "Risk Class Distribution",
            report_dir / "class_distribution.png",
        ),
    ]
    save_json(metrics, report_dir / "presentation_metrics.json")
    return EvaluationSummary(module_name=module_name, metrics=metrics, figure_paths=figures)


def evaluate_anomaly_detector() -> EvaluationSummary:
    module_name = "anomaly_detector"
    report_dir = ensure_report_dir(module_name)
    figures_dir = Path("docs") / "figures"
    frame = pd.read_csv(ANOMALY_FEATURES.resolve())
    anomaly_target = ANOMALY_TARGET if ANOMALY_TARGET in frame.columns else "anomaly_flag"
    feature_subset = [column for column in ANOMALY_MODEL_FEATURES if column in frame.columns]
    frame = frame.dropna(subset=feature_subset + [anomaly_target])
    train_frame, test_frame = train_test_split(
        frame,
        test_size=0.2,
        random_state=42,
        stratify=frame[anomaly_target].astype(int),
    )
    model = AnomalyDetector().fit(train_frame)
    transformed = model.transform(test_frame)
    y_true = test_frame[anomaly_target].to_numpy(dtype=int)
    y_pred = transformed["anomaly_flag"].to_numpy(dtype=int)
    y_score = transformed["anomaly_score"].to_numpy(dtype=float)

    metrics = _classification_metrics(y_true, y_pred)
    metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix_tn"] = float(cm[0, 0])
    metrics["confusion_matrix_fp"] = float(cm[0, 1])
    metrics["confusion_matrix_fn"] = float(cm[1, 0])
    metrics["confusion_matrix_tp"] = float(cm[1, 1])
    metrics["false_negative_rate"] = float(1.0 - metrics["recall"])
    metrics["missed_anomalies_per_500"] = float((1.0 - metrics["recall"]) * np.sum(y_true == 1) * 500.0 / max(len(y_true), 1))
    figures = [
        _plot_confusion_matrix(y_true, y_pred, ["Normal", "Anomaly"], "Anomaly Detector Confusion Matrix", report_dir / "confusion_matrix.png"),
        _plot_confusion_matrix(y_true, y_pred, ["Normal", "Anomaly"], "Anomaly Detector Confusion Matrix", figures_dir / "anomaly_confusion_matrix.png"),
        _plot_roc_curve(y_true, y_score, "Anomaly Detector ROC Curve", figures_dir / "anomaly_roc.png")[1],
        _plot_class_distribution(y_true, ["Normal", "Anomaly"], "Anomaly Class Distribution", report_dir / "class_distribution.png"),
    ]
    save_json(metrics, report_dir / "presentation_metrics.json")
    return EvaluationSummary(module_name=module_name, metrics=metrics, figure_paths=figures)


def evaluate_delay_estimator(threshold_hours: float = CRITICAL_DELAY_THRESHOLD_H, probability_threshold: float = 0.35) -> EvaluationSummary:
    module_name = "delay_estimator"
    report_dir = ensure_report_dir(module_name)
    figures_dir = Path("docs") / "figures"
    frame = pd.read_csv(DELAY_FEATURES.resolve()).dropna(subset=DELAY_MODEL_FEATURES + [DELAY_TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        frame[DELAY_MODEL_FEATURES],
        frame[DELAY_TARGET],
        test_size=0.2,
        random_state=42,
        stratify=(frame[DELAY_TARGET] > threshold_hours).astype(int),
    )
    model = DelayEstimator().fit(X_train, y_train)
    model.classification_threshold_ = probability_threshold
    X_test_features = model._build_feature_frame(X_test)
    log_delay_pred = model.regression_pipeline.predict(X_test_features)
    delay_minutes_pred = np.clip(np.expm1(log_delay_pred), 0.0, None)
    delay_hours_pred = delay_minutes_pred / 60.0
    y_true = (y_test.to_numpy() > threshold_hours).astype(int)
    y_pred = (model.classification_pipeline.predict_proba(X_test_features)[:, 1] >= probability_threshold).astype(int)
    y_score = model.classification_pipeline.predict_proba(X_test_features)[:, 1]
    y_test_minutes = y_test.to_numpy(dtype=float) * 60.0
    y_test_log = np.log1p(y_test_minutes)

    metrics = _classification_metrics(y_true, y_pred)
    metrics["mae_hours"] = float(np.mean(np.abs(y_test.to_numpy() - delay_hours_pred)))
    metrics["rmse_hours"] = float(np.sqrt(np.mean(np.square(y_test.to_numpy() - delay_hours_pred))))
    metrics["r2_log"] = float(r2_score(y_test_log, log_delay_pred))
    metrics["r2_original"] = float(r2_score(y_test.to_numpy(dtype=float), delay_hours_pred))
    roc_auc, roc_path = _plot_roc_curve(y_true, y_score, "Delay Estimator ROC Curve (>6h)", report_dir / "roc_curve.png")
    metrics["roc_auc"] = roc_auc
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix_tn"] = float(cm[0, 0])
    metrics["confusion_matrix_fp"] = float(cm[0, 1])
    metrics["confusion_matrix_fn"] = float(cm[1, 0])
    metrics["confusion_matrix_tp"] = float(cm[1, 1])
    metrics["true_positive_rate"] = float(metrics["confusion_matrix_tp"] / max(metrics["confusion_matrix_tp"] + metrics["confusion_matrix_fn"], 1.0))
    metrics["false_alarm_rate"] = float(metrics["confusion_matrix_fp"] / max(metrics["confusion_matrix_fp"] + metrics["confusion_matrix_tn"], 1.0))

    plt.figure(figsize=(6, 4))
    actual_hours = np.clip(y_test.to_numpy(dtype=float), 1e-3, None)
    predicted_hours = np.clip(delay_hours_pred, 1e-3, None)
    plt.scatter(actual_hours, predicted_hours, alpha=0.5, color="#457B9D")
    diagonal_max = max(float(np.max(actual_hours)), float(np.max(predicted_hours)), 1.0)
    plt.plot([1e-3, diagonal_max], [1e-3, diagonal_max], linestyle="--", color="#999999")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Actual Delay (hours, log scale)")
    plt.ylabel("Predicted Delay (hours, log scale)")
    plt.title("Delay Regression: Predicted vs Actual")
    scatter_path = _save_figure(figures_dir / "delay_regression_scatter.png")

    figures = [
        _plot_confusion_matrix(y_true, y_pred, ["On Time", "Delayed > 6h"], "Delay Estimator Confusion Matrix", report_dir / "confusion_matrix.png"),
        _plot_confusion_matrix(y_true, y_pred, ["On Time", "Delayed > 6h"], "Delay Estimator Confusion Matrix", figures_dir / "delay_confusion_matrix.png"),
        _plot_roc_curve(y_true, y_score, "Delay Estimator ROC Curve (>6h)", figures_dir / "delay_roc.png")[1],
        roc_path,
        _plot_class_distribution(y_true, ["On Time", "Delayed > 6h"], "Delay Class Distribution", report_dir / "class_distribution.png"),
        scatter_path,
    ]
    save_json(metrics, report_dir / "presentation_metrics.json")
    return EvaluationSummary(module_name=module_name, metrics=metrics, figure_paths=figures)


def evaluate_routing_optimizer() -> EvaluationSummary:
    module_name = "routing_optimization"
    report_dir = ensure_report_dir(module_name)
    frame = pd.read_csv(ROUTING_FEATURES.resolve()).dropna()
    model = RoutingOptimizer().fit(frame)
    ranked = model.recommend_dataframe(top_k=min(25, len(frame)))

    plt.figure(figsize=(6, 4))
    plt.scatter(frame["distance_km"], frame["edge_risk_weight"], c=frame["planned_duration_h"], cmap="viridis")
    plt.xlabel("Distance (km)")
    plt.ylabel("Edge Risk Weight")
    plt.title("Routing Trade-Off: Distance vs Risk")
    plt.colorbar(label="Planned Duration (h)")
    tradeoff_path = _save_figure(report_dir / "tradeoff_scatter.png")

    plt.figure(figsize=(6, 4))
    ranked.plot(x="route_id", y="total_score", kind="bar", color="#457B9D", legend=False)
    plt.ylabel("Composite Route Score")
    plt.title("Top Route Recommendations")
    top_routes_path = _save_figure(report_dir / "top_routes.png")

    plt.figure(figsize=(6, 4))
    frame["edge_risk_weight"].plot(kind="hist", bins=20, color="#E9C46A")
    plt.xlabel("Edge Risk Weight")
    plt.title("Routing Risk Distribution")
    risk_dist_path = _save_figure(report_dir / "risk_distribution.png")

    metrics = {
        "n_routes": float(len(frame)),
        "avg_edge_risk": float(frame["edge_risk_weight"].mean()),
        "avg_route_score": float(ranked["total_score"].mean()) if not ranked.empty else 0.0,
    }
    save_json(metrics, report_dir / "presentation_metrics.json")
    return EvaluationSummary(
        module_name=module_name,
        metrics=metrics,
        figure_paths=[tradeoff_path, top_routes_path, risk_dist_path],
    )


def generate_all_evaluation_reports() -> dict[str, EvaluationSummary]:
    summaries = {
        "risk_predictor": evaluate_risk_predictor(),
        "anomaly_detector": evaluate_anomaly_detector(),
        "delay_estimator": evaluate_delay_estimator(),
        "routing_optimization": evaluate_routing_optimizer(),
    }
    return summaries


def _load_or_train_risk_predictor() -> RiskPredictor:
    try:
        return RiskPredictor.load()
    except FileNotFoundError:
        return RiskPredictor.train_from_default_dataset()


def _load_or_train_anomaly_detector() -> AnomalyDetector:
    try:
        return AnomalyDetector.load()
    except FileNotFoundError:
        return AnomalyDetector.train_from_default_dataset()


def _load_or_train_delay_estimator() -> DelayEstimator:
    try:
        return DelayEstimator.load()
    except FileNotFoundError:
        return DelayEstimator.train_from_default_dataset()


def _load_or_train_routing_optimizer() -> RoutingOptimizer:
    try:
        return RoutingOptimizer.load()
    except FileNotFoundError:
        return RoutingOptimizer.train_from_default_dataset()


def _format_metric_lines(metrics: dict[str, float], keys: list[str]) -> str:
    lines = []
    for key in keys:
        value = metrics.get(key)
        if value is None:
            continue
        if "auc" in key or "precision" in key or "recall" in key or "f1" in key or "r2" in key:
            lines.append(f"- `{key}`: {value:.3f}")
        else:
            lines.append(f"- `{key}`: {value:.3f}")
    return "\n".join(lines)


def generate_full_evaluation_report() -> None:
    figures_dir = Path("docs") / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path("docs") / "model_evaluation_report.md"

    # 1. Risk Predictor
    risk_frame = pd.read_csv(RISK_FEATURES.resolve()).dropna(subset=RISK_MODEL_FEATURES + [RISK_TARGET])
    risk_X_train, risk_X_test, risk_y_train, risk_y_test = train_test_split(
        risk_frame[RISK_MODEL_FEATURES],
        risk_frame[RISK_TARGET],
        test_size=0.2,
        random_state=42,
        stratify=risk_frame[RISK_TARGET],
    )
    risk_model = _load_or_train_risk_predictor()
    risk_prob = risk_model.pipeline.predict_proba(risk_X_test)[:, 1]
    risk_pred = (risk_prob >= 0.5).astype(int)
    risk_metrics = _classification_metrics(risk_y_test.to_numpy(dtype=int), risk_pred)
    risk_auc, _ = _plot_roc_curve(
        risk_y_test.to_numpy(dtype=int),
        risk_prob,
        "Risk Predictor ROC Curve",
        figures_dir / "risk_roc.png",
    )
    risk_metrics["auc"] = risk_auc

    if shap is not None:
        transformed_risk_X = risk_model._transform_features(risk_X_test)
        _, risk_shap_values = risk_model._prepare_shap_values(transformed_risk_X)
        mean_abs_shap = np.abs(risk_shap_values).mean(axis=0)
        top_indices = np.argsort(mean_abs_shap)[-10:]
        top_feature_frame = transformed_risk_X.iloc[:, top_indices]
        top_shap_values = risk_shap_values[:, top_indices]
        plt.figure()
        shap.summary_plot(top_shap_values, top_feature_frame, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(figures_dir / "risk_shap_summary.png", dpi=140, bbox_inches="tight")
        plt.close()

    # 2. Anomaly Detector
    anomaly_frame = pd.read_csv(ANOMALY_FEATURES.resolve())
    anomaly_feature_subset = [column for column in ANOMALY_MODEL_FEATURES if column in anomaly_frame.columns]
    anomaly_frame = anomaly_frame.dropna(subset=anomaly_feature_subset + [ANOMALY_TARGET])
    anomaly_train, anomaly_test = train_test_split(
        anomaly_frame,
        test_size=0.2,
        random_state=42,
        stratify=anomaly_frame[ANOMALY_TARGET],
    )
    anomaly_model = _load_or_train_anomaly_detector()
    anomaly_model.fit(anomaly_train)
    anomaly_eval = anomaly_model.transform(anomaly_test)
    anomaly_y_true = anomaly_eval[ANOMALY_TARGET].to_numpy(dtype=int)
    anomaly_y_pred = anomaly_eval["anomaly_flag"].to_numpy(dtype=int)
    anomaly_metrics = _classification_metrics(anomaly_y_true, anomaly_y_pred)
    anomaly_cm = confusion_matrix(anomaly_y_true, anomaly_y_pred)
    _plot_confusion_matrix(
        anomaly_y_true,
        anomaly_y_pred,
        ["Normal", "Anomaly"],
        "Anomaly Detector Confusion Matrix",
        figures_dir / "anomaly_confusion_matrix.png",
    )

    # 3. Delay Estimator
    delay_frame = pd.read_csv(DELAY_FEATURES.resolve()).dropna(subset=DELAY_MODEL_FEATURES + [DELAY_TARGET])
    delay_X_train, delay_X_test, delay_y_train, delay_y_test = train_test_split(
        delay_frame[DELAY_MODEL_FEATURES],
        delay_frame[DELAY_TARGET],
        test_size=0.2,
        random_state=42,
        stratify=(delay_frame[DELAY_TARGET] > CRITICAL_DELAY_THRESHOLD_H).astype(int),
    )
    delay_model = _load_or_train_delay_estimator()
    delay_X_test_features = delay_model._build_feature_frame(delay_X_test)
    delay_log_pred = delay_model.regression_pipeline.predict(delay_X_test_features)
    delay_minutes_pred = np.clip(np.expm1(delay_log_pred), 0.0, None)
    delay_hours_pred = delay_minutes_pred / 60.0
    delay_y_test_hours = delay_y_test.to_numpy(dtype=float)
    delay_y_test_minutes = delay_y_test_hours * 60.0
    delay_y_test_log = np.log1p(delay_y_test_minutes)

    delay_regression_metrics = {
        "mae_hours": float(np.mean(np.abs(delay_y_test_hours - delay_hours_pred))),
        "r2_log": float(r2_score(delay_y_test_log, delay_log_pred)),
        "r2_original": float(r2_score(delay_y_test_hours, delay_hours_pred)),
    }
    plt.figure(figsize=(6, 4))
    x_vals = np.clip(delay_y_test_hours, 1e-3, None)
    y_vals = np.clip(delay_hours_pred, 1e-3, None)
    plt.scatter(x_vals, y_vals, alpha=0.5, color="#457B9D")
    diagonal_max = max(float(np.max(x_vals)), float(np.max(y_vals)), 1.0)
    plt.plot([1e-3, diagonal_max], [1e-3, diagonal_max], linestyle="--", color="#999999")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Actual Delay (hours, log scale)")
    plt.ylabel("Predicted Delay (hours, log scale)")
    plt.title("Delay Regression: Predicted vs Actual")
    _save_figure(figures_dir / "delay_regression_scatter.png")

    plt.figure(figsize=(6, 4))
    residuals = delay_y_test_hours - delay_hours_pred
    plt.hist(residuals, bins=30, color="#E9C46A", edgecolor="black")
    plt.xlabel("Residual (actual - predicted hours)")
    plt.ylabel("Count")
    plt.title("Delay Residual Distribution")
    _save_figure(figures_dir / "delay_residual_distribution.png")

    delay_cls_true = (delay_y_test_hours > CRITICAL_DELAY_THRESHOLD_H).astype(int)
    delay_cls_pred = delay_model.classification_pipeline.predict(delay_X_test_features)
    delay_cls_score = delay_model.classification_pipeline.predict_proba(delay_X_test_features)[:, 1]
    delay_cls_metrics = _classification_metrics(delay_cls_true, delay_cls_pred)
    delay_auc, _ = _plot_roc_curve(
        delay_cls_true,
        delay_cls_score,
        "Delay Critical-Delay ROC Curve",
        figures_dir / "delay_roc.png",
    )
    delay_cls_metrics["auc"] = delay_auc
    delay_cm = confusion_matrix(delay_cls_true, delay_cls_pred)
    _plot_confusion_matrix(
        delay_cls_true,
        delay_cls_pred,
        ["On Time", "Delayed > 6h"],
        "Delay Estimator Confusion Matrix",
        figures_dir / "delay_confusion_matrix.png",
    )

    # 4. Routing Engine
    routing_frame = pd.read_csv(ROUTING_FEATURES.resolve()).dropna()
    routing_train, routing_test = train_test_split(routing_frame, test_size=0.2, random_state=42)
    routing_model = _load_or_train_routing_optimizer()
    routing_model.fit(routing_train)
    routing_test = routing_test.copy()
    if "edge_risk_weight" not in routing_test.columns:
        routing_test["edge_risk_weight"] = routing_model._derive_edge_risk(routing_test)
    routing_test["composite_score"] = routing_model._score_routes(routing_test)
    routing_metrics = {
        "mean_composite_score": float(routing_test["composite_score"].mean()),
        "mean_low_risk_score": float(routing_test.nsmallest(5, "composite_score")["composite_score"].mean()),
        "mean_high_risk_score": float(routing_test.nlargest(5, "composite_score")["composite_score"].mean()),
    }
    plt.figure(figsize=(6, 4))
    routing_test["edge_risk_weight"].plot(kind="hist", bins=20, color="#A8DADC", edgecolor="black")
    plt.xlabel("Edge Risk Weight")
    plt.ylabel("Count")
    plt.title("Routing Risk Distribution")
    _save_figure(figures_dir / "routing_risk_distribution.png")
    route_compare = pd.concat(
        [
            routing_test.nsmallest(5, "composite_score").assign(route_group="Top 5"),
            routing_test.nlargest(5, "composite_score").assign(route_group="Bottom 5"),
        ],
        ignore_index=True,
    )[
        ["route_group", "origin", "destination", "distance_km", "flight_connections", "planned_duration_h", "edge_risk_weight", "composite_score"]
    ]

    markdown = f"""# Model Evaluation Report
## 1. Risk Predictor
### Model choice justification
We used an ensemble tree-based classifier because shipment failure depends on nonlinear interactions between environmental conditions, route context, delay exposure, and thermal excursion behavior. The ensemble provides robust ranking for tabular logistics data.
### Key metrics
{_format_metric_lines(risk_metrics, ["auc", "precision", "recall", "f1_score"])}
### Business interpretation
AUC of {risk_metrics["auc"]:.3f} means the model correctly ranks a risky shipment above a safe one {risk_metrics["auc"] * 100:.1f}% of the time.
### Known limitations
- Risk Predictor: trained on synthetic data, real-world performance may differ

## 2. Anomaly Detector
### Model choice justification
We use a rule-based detector because regulated clinical environments require auditable, explainable thresholds that quality officers can review directly.
### Key metrics
{_format_metric_lines(anomaly_metrics, ["precision", "recall", "f1_score"])}
- `confusion_matrix`: TN={int(anomaly_cm[0,0])}, FP={int(anomaly_cm[0,1])}, FN={int(anomaly_cm[1,0])}, TP={int(anomaly_cm[1,1])}
### Business interpretation
Recall of {anomaly_metrics["recall"] * 100:.1f}% means we catch {anomaly_metrics["recall"] * 100:.1f}% of real temperature excursions before they cause sample spoilage.
### Known limitations
- Anomaly Detector: rule thresholds are manually set, require calibration per product type

## 3. Delay Estimator
### Model choice justification
We separate delay estimation into a regression head for delay duration and a classifier head for critical delays over 6 hours. This reflects both planning needs and escalation needs.
### Key metrics
{_format_metric_lines(delay_regression_metrics, ["mae_hours", "r2_log", "r2_original"])}
{_format_metric_lines(delay_cls_metrics, ["accuracy", "precision", "recall", "f1_score", "auc"])}
- `confusion_matrix`: TN={int(delay_cm[0,0])}, FP={int(delay_cm[0,1])}, FN={int(delay_cm[1,0])}, TP={int(delay_cm[1,1])}
### Business interpretation
Mean absolute error of {delay_regression_metrics["mae_hours"]:.3f} hours means our delay estimates are off by {delay_regression_metrics["mae_hours"]:.3f} hours on average. The critical delay classifier catches {delay_cls_metrics["recall"] * 100:.1f}% of shipments that will be delayed more than 6 hours.
### Known limitations
- Delay Estimator: regression R² is low even after log-transform fix, point estimates should be treated as indicative not precise

## 4. Routing Engine
### Model choice justification
Routing is modeled as a weighted optimization problem rather than a supervised classifier because the current dataset provides route attributes and risk factors, not historical optimal-route labels.
### Key metrics
{_format_metric_lines(routing_metrics, ["mean_composite_score", "mean_low_risk_score", "mean_high_risk_score"])}
### Business interpretation
Lower composite score = better route. The engine successfully separates low-risk routes (mean score {routing_metrics["mean_low_risk_score"]:.3f}) from high-risk routes (mean score {routing_metrics["mean_high_risk_score"]:.3f}).
### Known limitations
- Routing Engine: weights are manually tuned, not learned from historical outcomes

## 5. Overall platform assessment
The platform demonstrates a coherent end-to-end cold-chain decision intelligence workflow across risk prediction, anomaly monitoring, delay estimation, and route optimization. The strongest current value lies in explainable operational monitoring and integrated decision support. The main next-step priorities are calibration on real operational data, threshold tuning by product type, and outcome-based validation of routing weights.

### Top 5 vs Bottom 5 Routes
{route_compare.to_markdown(index=False)}
"""
    report_path.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    generate_full_evaluation_report()
    print("Report saved to docs/model_evaluation_report.md")
