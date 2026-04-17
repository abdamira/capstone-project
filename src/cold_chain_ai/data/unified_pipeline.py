from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from cold_chain_ai.config.settings import PATHS
from cold_chain_ai.data.synthetic_shipments import FRENCH_CITIES, build_synthetic_shipment_profiles
from cold_chain_ai.data.weather_api import WeatherService


PRIMARY_UNIFIED_PATH = PATHS.data_processed / "unified_shipments.csv"


def _load_or_generate_unified_dataset(limit: int | None = None) -> pd.DataFrame:
    n_shipments = limit or 500
    if PRIMARY_UNIFIED_PATH.exists():
        frame = pd.read_csv(PRIMARY_UNIFIED_PATH)
        frame = _normalize_unified_schema(frame)
        if not _is_france_truck_dataset(frame):
            frame = build_synthetic_shipment_profiles(n_shipments=n_shipments)
    else:
        frame = build_synthetic_shipment_profiles(n_shipments=n_shipments)
    frame = _normalize_unified_schema(frame)
    if limit is not None:
        frame = frame.head(limit).copy()
    return frame


def _is_france_truck_dataset(frame: pd.DataFrame) -> bool:
    if frame.empty:
        return False
    required = {"origin", "destination", "truck_id", "shipment_id", "route_id"}
    if not required.issubset(frame.columns):
        return False
    origins = set(frame["origin"].dropna().astype(str).unique())
    destinations = set(frame["destination"].dropna().astype(str).unique())
    all_cities = origins | destinations
    if not all_cities:
        return False
    if not all(city in FRENCH_CITIES for city in all_cities):
        return False
    if "flight_connections" in frame.columns and pd.to_numeric(frame["flight_connections"], errors="coerce").fillna(0).gt(0).any():
        return False
    if "transport_mode" in frame.columns and not frame["transport_mode"].astype(str).str.contains("Truck", case=False, na=False).all():
        return False
    return True


def _normalize_unified_schema(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()

    if "delay_h" not in normalized.columns:
        if "eta_delay_h" in normalized.columns:
            normalized["delay_h"] = pd.to_numeric(normalized["eta_delay_h"], errors="coerce").fillna(0.0)
        elif "delay_minutes" in normalized.columns:
            normalized["delay_h"] = pd.to_numeric(normalized["delay_minutes"], errors="coerce").fillna(0.0) / 60.0
        else:
            normalized["delay_h"] = 0.0

    if "delay_minutes" not in normalized.columns:
        normalized["delay_minutes"] = pd.to_numeric(normalized["delay_h"], errors="coerce").fillna(0.0) * 60.0

    if "airline_reliability" not in normalized.columns:
        if "carrier_reliability" in normalized.columns:
            normalized["airline_reliability"] = pd.to_numeric(normalized["carrier_reliability"], errors="coerce").fillna(0.85)
        else:
            normalized["airline_reliability"] = 0.85

    if "temperature_c" not in normalized.columns:
        if "cargo_temperature_c" in normalized.columns:
            normalized["temperature_c"] = pd.to_numeric(normalized["cargo_temperature_c"], errors="coerce").fillna(0.0)
        else:
            normalized["temperature_c"] = 0.0

    if "rolling_mean" not in normalized.columns:
        fallback_mean = normalized["temperature_c"] if "temperature_c" in normalized.columns else 0.0
        normalized["rolling_mean"] = pd.to_numeric(normalized.get("ambient_temperature_c", fallback_mean), errors="coerce").fillna(pd.to_numeric(fallback_mean, errors="coerce").fillna(0.0) if hasattr(fallback_mean, "fillna") else 0.0)

    if "rolling_std" not in normalized.columns:
        if "vibration_index" in normalized.columns:
            normalized["rolling_std"] = pd.to_numeric(normalized["vibration_index"], errors="coerce").fillna(0.25)
        else:
            normalized["rolling_std"] = 0.25

    if "deviation" not in normalized.columns:
        if "min_allowed_temp_c" in normalized.columns and "max_allowed_temp_c" in normalized.columns:
            midpoint = (
                pd.to_numeric(normalized["min_allowed_temp_c"], errors="coerce").fillna(0.0)
                + pd.to_numeric(normalized["max_allowed_temp_c"], errors="coerce").fillna(0.0)
            ) / 2.0
            normalized["deviation"] = (pd.to_numeric(normalized["temperature_c"], errors="coerce").fillna(0.0) - midpoint).abs()
        else:
            normalized["deviation"] = pd.to_numeric(normalized["anomaly_score"], errors="coerce").fillna(0.0)

    if "normalized_deviation" not in normalized.columns:
        normalized["normalized_deviation"] = pd.to_numeric(normalized.get("anomaly_score", 0.0), errors="coerce").fillna(0.0)

    if "anomaly_flag" not in normalized.columns:
        normalized["anomaly_flag"] = (pd.to_numeric(normalized.get("anomaly_score", 0.0), errors="coerce").fillna(0.0) >= 0.5).astype(int)

    if "anomaly_reason" not in normalized.columns:
        normalized["anomaly_reason"] = normalized["anomaly_flag"].apply(
            lambda flag: "Derived alert: elevated sensor anomaly score" if int(flag) == 1 else "No anomaly detected"
        )

    if "risk_level" not in normalized.columns:
        normalized["risk_level"] = pd.cut(
            pd.to_numeric(normalized.get("risk_score", 0.0), errors="coerce").fillna(0.0),
            bins=[-0.001, 0.30, 0.50, 0.70, 1.0],
            labels=["SAFE", "MODERATE", "HIGH", "CRITICAL"],
            include_lowest=True,
        ).astype(str)

    if "risk_category" not in normalized.columns:
        normalized["risk_category"] = normalized["risk_level"]

    if "route_label" not in normalized.columns and "origin" in normalized.columns and "destination" in normalized.columns:
        normalized["route_label"] = normalized["origin"].astype(str) + " -> " + normalized["destination"].astype(str)

    if "origin_region" not in normalized.columns:
        normalized["origin_region"] = "Unknown"

    if "destination_region" not in normalized.columns:
        normalized["destination_region"] = "Unknown"

    if "viability_score" not in normalized.columns:
        normalized["viability_score"] = 1.0 - pd.to_numeric(normalized.get("risk_score", 0.0), errors="coerce").fillna(0.0)

    if "truck_type" not in normalized.columns:
        normalized["truck_type"] = "Road vehicle"

    if "temp_controlled" not in normalized.columns:
        normalized["temp_controlled"] = 1

    if "medication_type" not in normalized.columns:
        normalized["medication_type"] = "Clinical sample"

    if "medication_criticality" not in normalized.columns:
        normalized["medication_criticality"] = "high"

    if "customs_risk" not in normalized.columns:
        normalized["customs_risk"] = 0.0

    if "route_score" not in normalized.columns:
        normalized["route_score"] = pd.to_numeric(normalized.get("risk_score", 0.0), errors="coerce").fillna(0.0)

    if "flight_connections" not in normalized.columns:
        normalized["flight_connections"] = 0

    for column in ["fa6_mean", "fa6_max", "stress_mean", "stress_max", "accel_mean", "accel_max", "bag_id"]:
        if column not in normalized.columns:
            normalized[column] = 0.0 if column != "bag_id" else ""

    return normalized


def get_city_from_route(route_id: str) -> tuple[str, str]:
    normalized = route_id.strip().replace("->", "-")
    if "-" not in normalized:
        return normalized, normalized
    parts = [part.strip() for part in normalized.split("-")]
    if len(parts) == 2 and parts[0] in FRENCH_CITIES and parts[1] in FRENCH_CITIES:
        return parts[0], parts[1]
    for split_idx in range(1, len(parts)):
        origin = "-".join(parts[:split_idx]).strip()
        destination = "-".join(parts[split_idx:]).strip()
        if origin in FRENCH_CITIES and destination in FRENCH_CITIES:
            return origin, destination
    return parts[0], "-".join(parts[1:]).strip()


def enrich_with_live_weather(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    if "route_id" not in enriched.columns:
        enriched["route_id"] = enriched["origin"].astype(str) + "-" + enriched["destination"].astype(str)
    parsed = enriched["route_id"].astype(str).apply(get_city_from_route)
    enriched["origin_city"] = parsed.apply(lambda item: item[0])
    enriched["destination_city"] = parsed.apply(lambda item: item[1])

    weather_rows: list[dict[str, Any]] = []
    for route_id, origin_city, destination_city in (
        enriched[["route_id", "origin_city", "destination_city"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        try:
            route_weather = WeatherService.get_route_weather(origin_city, destination_city)
        except Exception:
            route_weather = {
                "origin": WeatherService._fallback_weather(origin_city),
                "destination": WeatherService._fallback_weather(destination_city),
                "combined_risk": 0.0,
                "risk_description": "Weather data unavailable",
            }
        weather_rows.append(
            {
                "route_id": route_id,
                "origin_city": origin_city,
                "destination_city": destination_city,
                "live_weather_risk": float(route_weather["combined_risk"]),
                "weather_description": str(route_weather["risk_description"]),
                "origin_temp_c": float(route_weather["origin"].get("temperature_c", 0.0)),
                "destination_temp_c": float(route_weather["destination"].get("temperature_c", 0.0)),
                "origin_weather": route_weather["origin"],
                "destination_weather": route_weather["destination"],
            }
        )

    weather_frame = pd.DataFrame(weather_rows)
    enriched = enriched.merge(weather_frame, on=["route_id", "origin_city", "destination_city"], how="left")
    return enriched


def build_unified_shipment_dataset(limit: int | None = None) -> pd.DataFrame:
    frame = _load_or_generate_unified_dataset(limit=limit)
    if "shipment_date" in frame.columns:
        frame["shipment_date"] = pd.to_datetime(frame["shipment_date"], errors="coerce")
    return frame


def get_operational_snapshot(limit: int | None = None) -> pd.DataFrame:
    snapshot = enrich_with_live_weather(build_unified_shipment_dataset(limit=limit))
    snapshot["weather_risk_live"] = snapshot["live_weather_risk"].fillna(snapshot["weather_risk"]).astype(float)
    snapshot["operational_risk"] = (
        0.25 * snapshot["weather_risk_live"].astype(float)
        + 0.20 * (snapshot["delay_h"].astype(float) / 10.0).clip(upper=1.0)
        + 0.20 * snapshot["anomaly_score"].astype(float)
        + 0.15 * (pd.to_numeric(snapshot.get("fa6_mean", 0.0), errors="coerce").fillna(0.0) * 5.0).clip(upper=1.0)
        + 0.10 * (pd.to_numeric(snapshot.get("stress_mean", 0.0), errors="coerce").fillna(0.0) / 2.0).clip(upper=1.0)
        + 0.10 * (1.0 - snapshot["airline_reliability"].astype(float))
    ).clip(lower=0.0, upper=1.0)
    snapshot["risk_level"] = pd.cut(
        snapshot["operational_risk"],
        bins=[-0.001, 0.30, 0.50, 0.70, 1.0],
        labels=["SAFE", "MODERATE", "HIGH", "CRITICAL"],
        include_lowest=True,
    ).astype(str)
    snapshot["risk_category"] = snapshot["risk_level"]
    return snapshot


def get_truck_view(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    snapshot = frame.copy() if frame is not None else get_operational_snapshot()
    columns = [
        "truck_id",
        "shipment_id",
        "route_label",
        "origin",
        "destination",
        "origin_region",
        "destination_region",
        "distance_km",
        "planned_duration_h",
        "delay_h",
        "anomaly_flag",
        "anomaly_score",
        "anomaly_reason",
        "temperature_c",
        "risk_score",
        "risk_level",
        "viability_score",
        "truck_type",
        "temp_controlled",
        "medication_type",
        "medication_criticality",
    ]
    available_columns = [column for column in columns if column in snapshot.columns]
    return snapshot[available_columns].drop_duplicates(subset=["truck_id"]).reset_index(drop=True)


def build_live_dashboard_dataset(limit: int | None = None) -> pd.DataFrame:
    return get_operational_snapshot(limit=limit)
