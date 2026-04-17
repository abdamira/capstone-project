from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FIGURES_DIR = Path("docs") / "figures"

RISK_METRICS = {
    "Macro AUC": 0.9613,
    "F1 Macro": 0.7752,
    "Recall High+Critical": 0.9500,
    "Accuracy": 0.8150,
}

ANOMALY_METRICS = {
    "AUC-ROC": 0.8084,
    "Precision": 0.6541,
    "Recall": 0.6552,
    "F1": 0.6547,
}

DELAY_CLASSIFICATION_METRICS = {
    "Precision": 0.2434,
    "Recall": 0.8125,
    "F1": 0.3746,
    "Accuracy": 0.4575,
}

DELAY_REGRESSION_METRICS = {
    "MAE (h)": 2.0875,
    "R2 Log": 0.1505,
    "R2 Original": -0.1379,
}

ROUTING_METRICS = {
    "Avg Composite Score": 0.4133,
    "Routes Evaluated / 2000": 1.0,
}


def _ensure_figures_dir() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _save_bar_chart(
    metrics: dict[str, float],
    title: str,
    ylabel: str,
    output_name: str,
    colors: list[str] | None = None,
    ylim: tuple[float, float] | None = None,
) -> Path:
    labels = list(metrics.keys())
    values = list(metrics.values())
    positions = np.arange(len(labels))
    palette = colors or ["#2E6F95"] * len(labels)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(positions, values, color=palette, edgecolor="#1F2937")
    ax.set_title(title, fontsize=14, weight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    for bar, value in zip(bars, values, strict=True):
        label = f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.02 if value >= 0 else -0.06),
            label,
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=10,
        )

    fig.tight_layout()
    output_path = FIGURES_DIR / output_name
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_grouped_rate_chart() -> Path:
    labels = ["Predicted anomaly rate", "True anomaly rate"]
    values = [0.3806, 0.38]
    colors = ["#C0392B", "#2E8B57"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="#1F2937")
    ax.set_title("Anomaly Detector Rate Alignment", fontsize=14, weight="bold")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 0.5)
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.01,
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    output_path = FIGURES_DIR / "anomaly_detector_rate_alignment.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_module_overview() -> Path:
    modules = ["Risk", "Anomaly", "Delay Cls", "Routing"]
    summary_scores = [0.9613, 0.8084, 0.4029, 1 - 0.4133]
    colors = ["#1F77B4", "#D62728", "#FF7F0E", "#2CA02C"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(modules, summary_scores, color=colors, edgecolor="#1F2937")
    ax.set_title("Module Performance Overview", fontsize=14, weight="bold")
    ax.set_ylabel("Normalized summary score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    annotations = [
        "AUC",
        "AUC",
        "F1",
        "1 - Avg Score",
    ]
    for bar, value, note in zip(bars, summary_scores, annotations, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}\n({note})",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    output_path = FIGURES_DIR / "module_performance_overview.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_module_metric_figures() -> list[Path]:
    _ensure_figures_dir()
    outputs = [
        _save_bar_chart(
            RISK_METRICS,
            "Risk Predictor Final Metrics",
            "Score",
            "risk_predictor_final_metrics.png",
            colors=["#0F766E", "#1D4ED8", "#B45309", "#475569"],
            ylim=(0, 1.05),
        ),
        _save_bar_chart(
            ANOMALY_METRICS,
            "Anomaly Detector Final Metrics",
            "Score",
            "anomaly_detector_final_metrics.png",
            colors=["#1D4ED8", "#B91C1C", "#D97706", "#475569"],
            ylim=(0, 1.05),
        ),
        _save_grouped_rate_chart(),
        _save_bar_chart(
            DELAY_CLASSIFICATION_METRICS,
            "Delay Estimator Classification Metrics",
            "Score",
            "delay_estimator_classification_metrics.png",
            colors=["#B91C1C", "#D97706", "#475569", "#1D4ED8"],
            ylim=(0, 1.05),
        ),
        _save_bar_chart(
            DELAY_REGRESSION_METRICS,
            "Delay Estimator Regression Metrics",
            "Value",
            "delay_estimator_regression_metrics.png",
            colors=["#7C3AED", "#0F766E", "#9CA3AF"],
            ylim=(-0.3, 2.4),
        ),
        _save_bar_chart(
            ROUTING_METRICS,
            "Routing Engine Summary Metrics",
            "Value",
            "routing_engine_final_metrics.png",
            colors=["#2563EB", "#059669"],
            ylim=(0, 1.1),
        ),
        _save_module_overview(),
    ]
    return outputs


if __name__ == "__main__":
    for output in generate_module_metric_figures():
        print(output)
