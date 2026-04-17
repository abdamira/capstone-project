from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from cold_chain_ai.data.catalog import ROUTING_FEATURES
from cold_chain_ai.utils.serialization import ensure_model_dir, ensure_report_dir, load_pickle, save_json, save_pickle

FEATURES = [
    "origin",
    "destination",
    "distance_km",
    "flight_connections",
    "planned_duration_h",
    "weather_risk",
    "customs_risk",
    "airline_reliability",
    "pkg_enc",
    "sample_enc",
]
MODULE_NAME = "routing_optimization"


@dataclass(slots=True)
class RouteRecommendation:
    route_id: str
    total_score: float
    estimated_time_minutes: float
    estimated_risk_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class RoutingOptimizer:
    """Rule-based multi-objective route ranking baseline."""

    def __init__(self, time_weight: float = 0.45, risk_weight: float = 0.4, connection_weight: float = 0.15) -> None:
        self.time_weight = time_weight
        self.risk_weight = risk_weight
        self.connection_weight = connection_weight
        self.route_frame_: pd.DataFrame | None = None
        self.metrics_: dict[str, float] = {}

    def fit(self, X: Any, y: Any | None = None) -> "RoutingOptimizer":
        frame = pd.DataFrame(X).copy()
        if "edge_risk_weight" not in frame.columns:
            frame["edge_risk_weight"] = self._derive_edge_risk(frame)
        frame["composite_score"] = self._score_routes(frame)
        self.route_frame_ = frame
        self.metrics_ = {
            "n_routes": float(len(frame)),
            "avg_composite_score": float(frame["composite_score"].mean()),
        }
        return self

    def recommend(self, X: Any, top_k: int = 3) -> list[RouteRecommendation]:
        frame = pd.DataFrame(X).copy()
        if "edge_risk_weight" not in frame.columns:
            frame["edge_risk_weight"] = self._derive_edge_risk(frame)
        if "composite_score" not in frame.columns:
            frame["composite_score"] = self._score_routes(frame)
        ranked = frame.sort_values(["composite_score", "planned_duration_h", "flight_connections"], ascending=[True, True, True]).head(top_k)

        recommendations: list[RouteRecommendation] = []
        for _, row in ranked.iterrows():
            route_id = f"{row['origin']}->{row['destination']}"
            recommendations.append(
                RouteRecommendation(
                    route_id=route_id,
                    total_score=float(row["composite_score"]),
                    estimated_time_minutes=float(row["planned_duration_h"] * 60.0),
                    estimated_risk_score=float(row["edge_risk_weight"]),
                    metadata={
                        "distance_km": float(row["distance_km"]),
                        "flight_connections": int(row["flight_connections"]),
                        "airline_reliability": float(row["airline_reliability"]),
                    },
                )
            )
        return recommendations

    def recommend_dataframe(
        self,
        origin: str | None = None,
        destination: str | None = None,
        top_k: int = 3,
        external_scores: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if self.route_frame_ is None:
            raise ValueError("RoutingOptimizer is not fitted.")

        frame = self.route_frame_.copy()
        if origin is not None:
            frame = frame[frame["origin"] == origin]
        if destination is not None:
            frame = frame[frame["destination"] == destination]
        if external_scores is not None:
            frame = frame.merge(external_scores, on="shipment_id", how="left")
            for column in ("risk_score", "delay_score", "anomaly_score"):
                if column in frame.columns:
                    frame["composite_score"] = frame["composite_score"] + frame[column].fillna(0.0) * 0.1

        payload = [asdict(item) for item in self.recommend(frame, top_k=top_k)]
        return pd.DataFrame(payload)

    def _derive_edge_risk(self, frame: pd.DataFrame) -> pd.Series:
        max_connections = max(float(frame["flight_connections"].astype(float).max()), 1.0)
        return (
            0.4 * frame["weather_risk"].astype(float)
            + 0.25 * frame["customs_risk"].astype(float)
            + 0.2 * (1.0 - frame["airline_reliability"].astype(float))
            + 0.15 * (frame["flight_connections"].astype(float) / max_connections)
        )

    def _score_routes(self, frame: pd.DataFrame) -> pd.Series:
        max_duration = max(float(frame["planned_duration_h"].astype(float).max()), 1.0)
        max_connections = max(float(frame["flight_connections"].astype(float).max()), 1.0)
        duration_norm = frame["planned_duration_h"].astype(float) / max_duration
        connection_norm = frame["flight_connections"].astype(float) / max_connections
        risk = frame["edge_risk_weight"].astype(float).clip(lower=0.0)
        return (
            self.time_weight * duration_norm
            + self.risk_weight * risk
            + self.connection_weight * connection_norm
        )

    @classmethod
    def train_from_default_dataset(cls) -> "RoutingOptimizer":
        frame = pd.read_csv(ROUTING_FEATURES.resolve())
        model = cls()
        model.fit(frame[FEATURES + ["shipment_id", "edge_risk_weight"]])
        model.save()
        return model

    def save(self, directory: Path | None = None) -> None:
        model_dir = directory or ensure_model_dir(MODULE_NAME)
        report_dir = ensure_report_dir(MODULE_NAME)
        save_pickle(self, model_dir / "model.pkl")
        if self.metrics_:
            save_json(self.metrics_, report_dir / "metrics.json")

    @classmethod
    def load(cls, directory: Path | None = None) -> "RoutingOptimizer":
        model_dir = directory or ensure_model_dir(MODULE_NAME)
        return load_pickle(model_dir / "model.pkl")
