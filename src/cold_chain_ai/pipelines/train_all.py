from __future__ import annotations

from cold_chain_ai.models.anomaly_detector.model import AnomalyDetector
from cold_chain_ai.models.delay_estimator.model import DelayEstimator
from cold_chain_ai.models.risk_predictor.model import RiskPredictor
from cold_chain_ai.models.routing_optimization.model import RoutingOptimizer


def train_all_modules() -> dict[str, dict[str, float]]:
    risk_model = RiskPredictor.train_from_default_dataset()
    anomaly_model = AnomalyDetector.train_from_default_dataset()
    delay_model = DelayEstimator.train_from_default_dataset()
    routing_model = RoutingOptimizer.train_from_default_dataset()

    return {
        "risk_predictor": risk_model.metrics_,
        "anomaly_detector": anomaly_model.metrics_,
        "delay_estimator": delay_model.metrics_,
        "routing_optimization": routing_model.metrics_,
    }


if __name__ == "__main__":
    report = train_all_modules()
    for module_name, metrics in report.items():
        print(module_name)
        for key, value in metrics.items():
            print(f"  {key}: {value}")
