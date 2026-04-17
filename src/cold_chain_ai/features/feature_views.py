from __future__ import annotations

import pandas as pd


ACTIVE_STATUSES = {"in_transit", "at_checkpoint", "delayed", "risk_alert"}


def build_risk_feature_view(unified_frame: pd.DataFrame) -> pd.DataFrame:
    return unified_frame[
        [
            "shipment_id",
            "distance_km",
            "planned_duration_h",
            "elapsed_duration_h",
            "eta_delay_h",
            "weather_risk",
            "customs_risk",
            "carrier_reliability",
            "cargo_temperature_c",
            "humidity_pct",
            "cooling_health_score",
            "trip_status",
        ]
    ].copy()


def build_anomaly_feature_view(unified_frame: pd.DataFrame) -> pd.DataFrame:
    return unified_frame[
        [
            "shipment_id",
            "sensor_serial",
            "timestamp",
            "cargo_temperature_c",
            "humidity_pct",
            "vibration_index",
            "door_open_count",
            "battery_level_pct",
            "cooling_health_score",
        ]
    ].copy()


def build_delay_feature_view(unified_frame: pd.DataFrame) -> pd.DataFrame:
    return unified_frame[
        [
            "shipment_id",
            "route_id",
            "origin",
            "destination",
            "distance_km",
            "remaining_distance_km",
            "planned_duration_h",
            "elapsed_duration_h",
            "eta_delay_h",
            "weather_risk",
            "traffic_risk",
            "customs_risk",
            "carrier_reliability",
        ]
    ].copy()


def build_routing_feature_view(unified_frame: pd.DataFrame) -> pd.DataFrame:
    return unified_frame[
        [
            "shipment_id",
            "route_id",
            "origin",
            "destination",
            "distance_km",
            "remaining_distance_km",
            "planned_duration_h",
            "weather_risk",
            "traffic_risk",
            "customs_risk",
            "carrier_reliability",
            "risk_score",
            "delay_probability",
        ]
    ].copy()


def build_live_operations_view(unified_frame: pd.DataFrame) -> pd.DataFrame:
    live_frame = unified_frame[unified_frame["trip_status"].isin(ACTIVE_STATUSES)].copy()
    live_frame["allowed_temperature_band"] = (
        live_frame["min_allowed_temp_c"].astype(str) + " to " + live_frame["max_allowed_temp_c"].astype(str) + " C"
    )
    return live_frame
