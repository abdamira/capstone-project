from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cold_chain_ai.config.settings import PATHS
from cold_chain_ai.data.synthetic_shipments import build_synthetic_shipment_profiles


def _ensure_processed_dir() -> Path:
    PATHS.data_processed.mkdir(parents=True, exist_ok=True)
    return PATHS.data_processed


def _build_risk_features(unified: pd.DataFrame) -> pd.DataFrame:
    frame = unified.copy()
    return pd.DataFrame(
        {
            "shipment_id": frame["shipment_id"],
            "distance_km": frame["distance_km"],
            "flight_connections": np.clip(np.round(frame["traffic_risk"] * 4), 1, 4).astype(int),
            "planned_duration_h": frame["planned_duration_h"],
            "actual_duration_h": frame["elapsed_duration_h"] + frame["eta_delay_h"],
            "delay_h": frame["eta_delay_h"],
            "pkg_enc": frame["package_type"].astype(int),
            "sample_enc": frame["sample_type"].astype(int),
            "origin_enc": pd.factorize(frame["origin"])[0],
            "dest_enc": pd.factorize(frame["destination"])[0],
            "weather_risk": frame["weather_risk"],
            "severe_weather": (frame["weather_risk"] >= 0.65).astype(int),
            "customs_risk": frame["customs_risk"],
            "airline_reliability": frame["carrier_reliability"],
            "month": frame["timestamp"].dt.month,
            "temp_mean": frame["ambient_temperature_c"],
            "temp_std": frame["vibration_index"],
            "temp_range": frame["max_allowed_temp_c"] - frame["min_allowed_temp_c"],
            "excursion_rate": np.clip(frame["anomaly_score"] * 0.75, 0.0, 1.0),
            "spoiled": (frame["risk_score"] >= 0.62).astype(int),
        }
    )


def _build_delay_features(unified: pd.DataFrame) -> pd.DataFrame:
    frame = unified.copy()
    return pd.DataFrame(
        {
            "shipment_id": frame["shipment_id"],
            "distance_km": frame["distance_km"],
            "flight_connections": np.clip(np.round(frame["traffic_risk"] * 4), 1, 4).astype(int),
            "planned_duration_h": frame["planned_duration_h"],
            "pkg_enc": frame["package_type"].astype(int),
            "sample_enc": frame["sample_type"].astype(int),
            "origin_enc": pd.factorize(frame["origin"])[0],
            "dest_enc": pd.factorize(frame["destination"])[0],
            "weather_risk": frame["weather_risk"],
            "severe_weather": (frame["weather_risk"] >= 0.65).astype(int),
            "customs_risk": frame["customs_risk"],
            "airline_reliability": frame["carrier_reliability"],
            "month": frame["timestamp"].dt.month,
            "delay_h": frame["eta_delay_h"],
        }
    )


def _build_routing_features(unified: pd.DataFrame) -> pd.DataFrame:
    frame = unified.copy()
    return pd.DataFrame(
        {
            "shipment_id": frame["shipment_id"],
            "origin": frame["origin"],
            "destination": frame["destination"],
            "distance_km": frame["distance_km"],
            "flight_connections": np.clip(np.round(frame["traffic_risk"] * 4), 1, 4).astype(int),
            "planned_duration_h": frame["planned_duration_h"],
            "weather_risk": frame["weather_risk"],
            "customs_risk": frame["customs_risk"],
            "airline_reliability": frame["carrier_reliability"],
            "pkg_enc": frame["package_type"].astype(int),
            "sample_enc": frame["sample_type"].astype(int),
            "edge_risk_weight": np.clip(
                0.4 * frame["weather_risk"] + 0.3 * frame["customs_risk"] + 0.3 * (1.0 - frame["carrier_reliability"]),
                0.0,
                1.0,
            ),
        }
    )


def _build_anomaly_features(unified: pd.DataFrame, readings_per_shipment: int = 8) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for _, row in unified.iterrows():
        midpoint = (float(row["min_allowed_temp_c"]) + float(row["max_allowed_temp_c"])) / 2.0
        for reading_index in range(readings_per_shipment):
            time_h = round(reading_index * 0.25, 2)
            drift = np.sin(reading_index / 2.0) * float(row["vibration_index"]) * 0.15
            temperature = float(row["cargo_temperature_c"]) + drift
            deviation = abs(temperature - midpoint)
            allowed_halfwidth = max((float(row["max_allowed_temp_c"]) - float(row["min_allowed_temp_c"])) / 2.0, 1e-6)
            normalized_dev = deviation / allowed_halfwidth
            rows.append(
                {
                    "shipment_id": row["shipment_id"],
                    "reading_index": reading_index,
                    "time_h": time_h,
                    "temperature_c": temperature,
                    "temp_min_allowed": float(row["min_allowed_temp_c"]),
                    "temp_max_allowed": float(row["max_allowed_temp_c"]),
                    "excursion": int(normalized_dev > 1.0),
                    "temp_rolling_mean": float(row["cargo_temperature_c"]),
                    "temp_rolling_std": float(row["vibration_index"]),
                    "range_midpoint": midpoint,
                    "deviation": deviation,
                    "allowed_halfwidth": allowed_halfwidth,
                    "normalized_dev": normalized_dev,
                }
            )
    return pd.DataFrame(rows)


def generate_synthetic_feature_views(n_shipments: int = 5000, random_seed: int = 42) -> dict[str, Path]:
    processed_dir = _ensure_processed_dir()
    unified = build_synthetic_shipment_profiles(n_shipments=n_shipments, random_seed=random_seed)

    outputs = {
        "features_risk": processed_dir / "features_risk.csv",
        "features_delay": processed_dir / "features_delay.csv",
        "features_routing": processed_dir / "features_routing.csv",
        "features_anomaly": processed_dir / "features_anomaly.csv",
        "unified_shipments": processed_dir / "unified_shipments.csv",
    }

    _build_risk_features(unified).to_csv(outputs["features_risk"], index=False)
    _build_delay_features(unified).to_csv(outputs["features_delay"], index=False)
    _build_routing_features(unified).to_csv(outputs["features_routing"], index=False)
    _build_anomaly_features(unified).to_csv(outputs["features_anomaly"], index=False)
    unified.to_csv(outputs["unified_shipments"], index=False)
    return outputs


if __name__ == "__main__":
    paths = generate_synthetic_feature_views()
    for name, path in paths.items():
        print(f"{name}: {path}")
