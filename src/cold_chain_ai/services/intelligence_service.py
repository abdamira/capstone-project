from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cold_chain_ai.data.unified_pipeline import build_live_dashboard_dataset, build_unified_shipment_dataset
from cold_chain_ai.models.anomaly_detector import AnomalyDetector
from cold_chain_ai.models.delay_estimator import DelayEstimator
from cold_chain_ai.models.risk_predictor import RiskPredictor
from cold_chain_ai.models.routing_optimization import RoutingOptimizer


RISK_COLORS = {
    "LOW": "#2A9D8F",
    "MODERATE": "#E9C46A",
    "HIGH": "#F4A261",
    "CRITICAL": "#E63946",
}


@dataclass(slots=True)
class DashboardBundle:
    risk_dashboard: pd.DataFrame
    route_suggestions: pd.DataFrame
    anomaly_alerts: pd.DataFrame
    historical_summary: pd.DataFrame
    carrier_comparison: pd.DataFrame


class LogisticsIntelligenceService:
    """Composes module outputs into operations-facing intelligence views."""

    def __init__(self) -> None:
        self.risk_model = RiskPredictor.train_from_default_dataset()
        self.anomaly_model = AnomalyDetector.train_from_default_dataset()
        self.delay_model = DelayEstimator.train_from_default_dataset()
        self.routing_model = RoutingOptimizer.train_from_default_dataset()

        self.unified_frame = build_unified_shipment_dataset()
        self.live_frame = build_live_dashboard_dataset()

    def build_risk_dashboard(self, limit: int = 100) -> pd.DataFrame:
        dashboard = self.live_frame[
            [
                "shipment_id",
                "truck_id",
                "route_id",
                "distance_km",
                "eta_delay_h",
                "weather_risk",
                "risk_score",
                "alert_level",
            ]
        ].copy()
        dashboard = dashboard.rename(columns={"eta_delay_h": "delay_h"})
        dashboard["risk_category"] = dashboard["risk_score"].apply(self._risk_category)
        dashboard["risk_color"] = dashboard["risk_category"].map(RISK_COLORS)
        dashboard["action"] = dashboard["risk_category"].map(
            {
                "LOW": "Monitor standard SOP",
                "MODERATE": "Increase thermal checks",
                "HIGH": "Prepare contingency carrier",
                "CRITICAL": "Escalate and reroute immediately",
            }
        )
        return dashboard.sort_values("risk_score", ascending=False).head(limit)

    def build_route_suggestions(self, top_k: int = 10) -> pd.DataFrame:
        external_scores = self.unified_frame[["shipment_id", "risk_score", "delay_probability", "anomaly_score"]].rename(
            columns={"delay_probability": "delay_score"}
        )

        recommendations = self.routing_model.recommend_dataframe(top_k=top_k, external_scores=external_scores)
        if recommendations.empty:
            return recommendations
        recommendations["confidence_interval"] = recommendations["estimated_risk_score"].apply(self._route_confidence)
        recommendations["temperature_stability"] = recommendations["estimated_risk_score"].apply(
            lambda score: "Stable" if score < 0.25 else "Watchlist" if score < 0.45 else "Fragile"
        )
        recommendations["recommended_action"] = recommendations["total_score"].apply(
            lambda score: "Primary candidate" if score < 0.55 else "Backup route"
        )
        return recommendations

    def build_anomaly_alerts(self, limit: int = 100) -> pd.DataFrame:
        live_sensor_frame = self.live_frame[
            [
                "shipment_id",
                "truck_id",
                "timestamp",
                "cargo_temperature_c",
                "humidity_pct",
                "vibration_index",
                "door_open_count",
                "battery_level_pct",
                "cooling_health_score",
                "anomaly_score",
            ]
        ].copy()
        live_sensor_frame["temperature_c"] = live_sensor_frame["cargo_temperature_c"]
        live_sensor_frame["temp_rolling_mean"] = live_sensor_frame["cargo_temperature_c"]
        live_sensor_frame["temp_rolling_std"] = live_sensor_frame["vibration_index"]
        live_sensor_frame["deviation"] = live_sensor_frame["humidity_pct"] / 100.0
        live_sensor_frame["normalized_dev"] = live_sensor_frame["anomaly_score"]
        predictions = self.anomaly_model.predict_dataframe(live_sensor_frame).rename(
            columns={"anomaly_score": "model_anomaly_score"}
        )
        alerts = pd.concat([live_sensor_frame.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
        alerts["reading_index"] = range(len(alerts))
        alerts["time_h"] = 0.0
        alerts["time_to_failure_minutes"] = alerts.apply(self._estimate_time_to_failure, axis=1)
        alerts["alert_message"] = alerts.apply(
            lambda row: (
                f"Sensor drift detected for {row['shipment_id']} on {row['truck_id']}."
                f" Estimated time to failure: {row['time_to_failure_minutes']} min."
            ),
            axis=1,
        )
        return alerts[alerts["is_anomaly"]].sort_values(
            ["severity", "anomaly_score", "time_to_failure_minutes"],
            ascending=[False, False, True],
        ).head(limit)

    def build_historical_summary(self) -> pd.DataFrame:
        merged = self.unified_frame[["shipment_id", "distance_km", "weather_risk", "eta_delay_h", "risk_score"]].copy()
        merged["delay_band"] = pd.cut(
            merged["eta_delay_h"],
            bins=[-0.001, 2, 6, float("inf")],
            labels=["On time", "Minor delay", "Major delay"],
        )
        merged["weather_band"] = pd.cut(
            merged["weather_risk"],
            bins=[-0.001, 0.33, 0.66, float("inf")],
            labels=["Low weather stress", "Medium weather stress", "High weather stress"],
        )
        summary = (
            merged.groupby("weather_band", observed=False)
            .agg(
                shipments=("shipment_id", "count"),
                avg_delay_h=("eta_delay_h", "mean"),
                avg_risk_score=("risk_score", "mean"),
            )
            .reset_index()
        )
        summary["on_time_rate"] = 1.0 - summary["avg_risk_score"].clip(0, 1) * 0.35
        return summary

    def build_carrier_comparison(self) -> pd.DataFrame:
        comparison = self.unified_frame.copy()
        comparison["carrier_band"] = pd.cut(
            comparison["carrier_reliability"],
            bins=[-0.001, 0.55, 0.75, float("inf")],
            labels=["Carrier Tier C", "Carrier Tier B", "Carrier Tier A"],
        )
        grouped = (
            comparison.groupby("carrier_band", observed=False)
            .agg(
                avg_delay_h=("eta_delay_h", "mean"),
                avg_risk_score=("risk_score", "mean"),
                avg_weather_risk=("weather_risk", "mean"),
                shipments=("shipment_id", "count"),
            )
            .reset_index()
        )
        grouped["recommended_usage"] = grouped["avg_risk_score"].apply(
            lambda score: "Use for critical samples" if score < 0.35 else "Use with mitigation" if score < 0.55 else "Avoid for sensitive cargo"
        )
        return grouped.sort_values(["avg_risk_score", "avg_delay_h"])

    def simulate_scenario(
        self,
        weather_multiplier: float = 1.0,
        delay_multiplier: float = 1.0,
        anomaly_penalty: float = 0.0,
    ) -> dict[str, float]:
        base_risk = float(self.unified_frame["weather_risk"].mean())
        base_delay = float(self.unified_frame["eta_delay_h"].mean())
        adjusted_risk = min(base_risk * weather_multiplier + anomaly_penalty, 1.0)
        adjusted_delay = max(base_delay * delay_multiplier, 0.0)
        resilience_score = max(0.0, 1.0 - (0.55 * adjusted_risk + 0.08 * adjusted_delay))
        return {
            "adjusted_risk_score": round(adjusted_risk, 3),
            "adjusted_delay_hours": round(adjusted_delay, 2),
            "network_resilience_score": round(resilience_score, 3),
        }

    def build_dashboard_bundle(self) -> DashboardBundle:
        return DashboardBundle(
            risk_dashboard=self.build_risk_dashboard(),
            route_suggestions=self.build_route_suggestions(),
            anomaly_alerts=self.build_anomaly_alerts(),
            historical_summary=self.build_historical_summary(),
            carrier_comparison=self.build_carrier_comparison(),
        )

    def _risk_category(self, risk_score: float) -> str:
        if risk_score >= 0.8:
            return "CRITICAL"
        if risk_score >= 0.6:
            return "HIGH"
        if risk_score >= 0.35:
            return "MODERATE"
        return "LOW"

    def _route_confidence(self, risk_score: float) -> str:
        if risk_score < 0.2:
            return "+/- 4%"
        if risk_score < 0.35:
            return "+/- 7%"
        return "+/- 11%"

    def _estimate_time_to_failure(self, row: pd.Series) -> int:
        deviation = abs(float(row["deviation"]))
        normalized = abs(float(row["normalized_dev"]))
        model_anomaly_score = float(row.get("model_anomaly_score", row.get("anomaly_score", 0.0)))
        urgency = deviation * 18.0 + normalized * 55.0 + model_anomaly_score * 25.0
        minutes = max(15, int(round(240 - urgency)))
        return minutes
