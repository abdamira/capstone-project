from __future__ import annotations

"""
France Cold-Chain Clinical Trial Dataset
-----------------------------------------
Scope: domestic truck transport within France only.
Routes: 51 city pairs between 12 major French cities.
Distance range: 110 - 930 km (real road distances).
Vehicle: temperature-controlled trucks only (no flights).

Rationale: Clinical trial sample logistics in France is dominated
by domestic ground transport between pharmaceutical hubs (Paris, Lille),
clinical research centres (Lyon, Toulouse, Strasbourg), and hospitals
(Marseille, Nantes, Nice). All distances are within the legal daily
driving limit for refrigerated transport vehicles (900 km/day).
Seasonal weather profiles reflect real French climate patterns
including summer heat risk (critical for cold-chain), winter ice/snow
risk on mountain routes (Lyon-Nice via Alps), and autumn fog/rain
in northern regions (Lille, Strasbourg).
"""

import math
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr


FRENCH_CITIES = {
    "Paris": {"lat": 48.8566, "lon": 2.3522, "region": "Ile-de-France", "site_type": "pharma_hub", "traffic_factor": 1.45},
    "Lyon": {"lat": 45.7640, "lon": 4.8357, "region": "Auvergne-Rhone-Alpes", "site_type": "clinical_lab", "traffic_factor": 1.25},
    "Marseille": {"lat": 43.2965, "lon": 5.3698, "region": "PACA", "site_type": "hospital", "traffic_factor": 1.30},
    "Toulouse": {"lat": 43.6047, "lon": 1.4442, "region": "Occitanie", "site_type": "research_ctr", "traffic_factor": 1.20},
    "Bordeaux": {"lat": 44.8378, "lon": -0.5792, "region": "Nouvelle-Aquitaine", "site_type": "clinical_lab", "traffic_factor": 1.15},
    "Nantes": {"lat": 47.2184, "lon": -1.5536, "region": "Pays de la Loire", "site_type": "hospital", "traffic_factor": 1.20},
    "Strasbourg": {"lat": 48.5734, "lon": 7.7521, "region": "Grand Est", "site_type": "research_ctr", "traffic_factor": 1.15},
    "Lille": {"lat": 50.6292, "lon": 3.0573, "region": "Hauts-de-France", "site_type": "pharma_hub", "traffic_factor": 1.25},
    "Nice": {"lat": 43.7102, "lon": 7.2620, "region": "PACA", "site_type": "hospital", "traffic_factor": 1.20},
    "Rennes": {"lat": 48.1173, "lon": -1.6778, "region": "Bretagne", "site_type": "clinical_lab", "traffic_factor": 1.10},
    "Montpellier": {"lat": 43.6119, "lon": 3.8772, "region": "Occitanie", "site_type": "research_ctr", "traffic_factor": 1.15},
    "Clermont": {"lat": 45.7797, "lon": 3.0863, "region": "Auvergne-Rhone-Alpes", "site_type": "clinical_lab", "traffic_factor": 1.10},
}

ROAD_DISTANCES_KM = {
    ("Paris", "Lyon"): 465,
    ("Paris", "Marseille"): 775,
    ("Paris", "Toulouse"): 680,
    ("Paris", "Bordeaux"): 580,
    ("Paris", "Nantes"): 385,
    ("Paris", "Strasbourg"): 490,
    ("Paris", "Lille"): 225,
    ("Paris", "Nice"): 930,
    ("Paris", "Rennes"): 350,
    ("Paris", "Montpellier"): 750,
    ("Paris", "Clermont"): 420,
    ("Lyon", "Marseille"): 315,
    ("Lyon", "Nice"): 470,
    ("Lyon", "Toulouse"): 540,
    ("Lyon", "Bordeaux"): 555,
    ("Lyon", "Strasbourg"): 490,
    ("Lyon", "Montpellier"): 290,
    ("Lyon", "Clermont"): 175,
    ("Lyon", "Nantes"): 610,
    ("Marseille", "Nice"): 200,
    ("Marseille", "Montpellier"): 170,
    ("Marseille", "Toulouse"): 405,
    ("Toulouse", "Bordeaux"): 245,
    ("Toulouse", "Montpellier"): 245,
    ("Bordeaux", "Nantes"): 340,
    ("Bordeaux", "Rennes"): 455,
    ("Nantes", "Rennes"): 110,
    ("Nantes", "Lille"): 580,
    ("Lille", "Strasbourg"): 525,
    ("Lille", "Rennes"): 500,
    ("Strasbourg", "Clermont"): 480,
    ("Nice", "Montpellier"): 330,
    ("Rennes", "Clermont"): 490,
}

MEDICATION_TYPES = [
    {"name": "Biological sample", "optimal_temp_c": 4.0, "max_variation": 2.0, "criticality": "high", "code": "BIO"},
    {"name": "Vaccine", "optimal_temp_c": 5.0, "max_variation": 3.0, "criticality": "high", "code": "VAC"},
    {"name": "Blood plasma", "optimal_temp_c": -20.0, "max_variation": 2.0, "criticality": "critical", "code": "BLP"},
    {"name": "Tissue sample", "optimal_temp_c": -80.0, "max_variation": 5.0, "criticality": "critical", "code": "TIS"},
    {"name": "Reagent kit", "optimal_temp_c": 8.0, "max_variation": 4.0, "criticality": "medium", "code": "REA"},
    {"name": "Cell therapy", "optimal_temp_c": 37.0, "max_variation": 1.0, "criticality": "critical", "code": "CEL"},
]

TRUCK_TYPES = [
    {"type": "refrigerated_van", "temp_control": True, "capacity_kg": 800, "reliability": 0.92, "label": "Refrigerated Van"},
    {"type": "isothermal_truck", "temp_control": True, "capacity_kg": 2000, "reliability": 0.88, "label": "Isothermal Truck"},
    {"type": "cryogenic_carrier", "temp_control": True, "capacity_kg": 500, "reliability": 0.95, "label": "Cryogenic Carrier"},
    {"type": "standard_courier", "temp_control": False, "capacity_kg": 200, "reliability": 0.75, "label": "Standard Courier"},
]

SEASONAL_PROFILES = {
    1: (-1, 0.35, "Winter - ice/snow risk"),
    2: (2, 0.30, "Winter - cold, frost possible"),
    3: (7, 0.20, "Early spring - variable"),
    4: (12, 0.15, "Spring - mild"),
    5: (16, 0.10, "Spring - good conditions"),
    6: (20, 0.08, "Summer - heat risk for cold chain"),
    7: (23, 0.20, "Summer - high heat, AC critical"),
    8: (23, 0.18, "Summer - high heat"),
    9: (18, 0.12, "Autumn - good conditions"),
    10: (13, 0.20, "Autumn - rain risk"),
    11: (6, 0.28, "Late autumn - fog, rain"),
    12: (2, 0.33, "Winter - cold, possible snow"),
}


@dataclass(slots=True)
class SyntheticGenerationConfig:
    n_shipments: int = 2000
    random_seed: int = 42
    augmentation_strength: float = 0.0


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    )
    return 2 * radius_km * math.asin(math.sqrt(a))


def get_road_distance(city_a: str, city_b: str) -> float:
    if (city_a, city_b) in ROAD_DISTANCES_KM:
        return float(ROAD_DISTANCES_KM[(city_a, city_b)])
    if (city_b, city_a) in ROAD_DISTANCES_KM:
        return float(ROAD_DISTANCES_KM[(city_b, city_a)])
    meta_a = FRENCH_CITIES[city_a]
    meta_b = FRENCH_CITIES[city_b]
    return round(haversine(meta_a["lat"], meta_a["lon"], meta_b["lat"], meta_b["lon"]) * 1.3, 1)


def _build_all_routes() -> list[tuple[str, str, float]]:
    cities = list(FRENCH_CITIES.keys())
    routes: list[tuple[str, str, float]] = []
    for idx, origin in enumerate(cities):
        for destination in cities[idx + 1 :]:
            road_km = get_road_distance(origin, destination)
            if road_km <= 850:
                routes.append((origin, destination, road_km))
    return routes


ALL_ROUTES = _build_all_routes()
CITY_INDEX = {city: idx for idx, city in enumerate(FRENCH_CITIES)}
MEDICATION_INDEX = {item["code"]: idx for idx, item in enumerate(MEDICATION_TYPES)}


def get_weather_risk(month: int, origin: str, destination: str, distance_km: float) -> float:
    base_temp, base_risk, _ = SEASONAL_PROFILES[month]
    mountain_pairs = {
        ("Lyon", "Nice"): 0.15,
        ("Lyon", "Marseille"): 0.05,
        ("Toulouse", "Montpellier"): 0.10,
        ("Clermont", "Lyon"): 0.12,
        ("Strasbourg", "Lyon"): 0.08,
    }
    mountain_bonus = 0.0
    for pair, bonus in mountain_pairs.items():
        if origin in pair and destination in pair:
            mountain_bonus = bonus
            break
    heat_bonus = max(0.0, (base_temp - 20) * 0.02)
    distance_bonus = min(distance_km / 5000.0, 0.15)
    return round(min(base_risk + mountain_bonus + heat_bonus + distance_bonus, 1.0), 4)


def compute_delay(distance_km: float, weather_risk: float, traffic_factor: float, month: int) -> tuple[float, float, float]:
    base_speed = 75 if distance_km > 200 else 60
    planned_h = distance_km / base_speed
    traffic_delay_h = max(0.0, random.gauss(0, 0.5) * traffic_factor)
    weather_delay_h = 0.0
    if weather_risk > 0.2:
        weather_delay_h = min(random.expovariate(1 / (weather_risk * 4)), 10.0)
    incident_delay_h = random.uniform(1.0, 6.0) if random.random() < 0.15 else 0.0
    rest_h = 0.75 if distance_km > 450 else 0.0
    total_delay_h = traffic_delay_h + weather_delay_h + incident_delay_h
    if random.random() < 0.05:
        total_delay_h += random.uniform(4.0, 12.0)
    actual_h = planned_h + total_delay_h + rest_h
    return round(planned_h, 4), round(actual_h, 4), round(total_delay_h, 4)


def assign_anomaly_ground_truth(
    weather_risk: float,
    truck_reliability: float,
    medication_criticality: str,
    month: int,
    distance_km: float,
) -> dict[str, Any]:
    p_anomaly = 0.15

    if weather_risk > 0.5:
        p_anomaly += 0.25
    elif weather_risk > 0.3:
        p_anomaly += 0.10

    if truck_reliability < 0.80:
        p_anomaly += 0.30
    elif truck_reliability < 0.88:
        p_anomaly += 0.10

    if distance_km > 600:
        p_anomaly += 0.10

    if month in [12, 1, 2]:
        p_anomaly += 0.08

    if month in [6, 7, 8]:
        p_anomaly += 0.10

    if medication_criticality == "critical":
        p_anomaly += 0.05
    elif medication_criticality == "high":
        p_anomaly += 0.02

    p_anomaly = min(p_anomaly, 0.85)
    is_anomaly = random.random() < p_anomaly

    if not is_anomaly:
        return {"is_anomaly": False, "anomaly_type": None}

    anomaly_types = [
        "cooling_failure",
        "door_breach",
        "sensor_drift",
        "external_heat_soak",
        "intermittent_fault",
    ]
    weights = [0.30, 0.20, 0.20, 0.20, 0.10]
    if truck_reliability < 0.80:
        weights = [0.50, 0.20, 0.15, 0.10, 0.05]
    if weather_risk > 0.5:
        weights = [0.15, 0.15, 0.15, 0.45, 0.10]

    anomaly_type = random.choices(anomaly_types, weights=weights)[0]
    return {"is_anomaly": True, "anomaly_type": anomaly_type}


def generate_iot_readings(
    optimal_temp_c: float,
    max_variation: float,
    duration_h: float,
    weather_risk: float,
    truck_reliability: float,
    anomaly_type: str | None = None,
    n_readings: int = 12,
) -> list[float]:
    readings: list[float] = []
    current_temp = optimal_temp_c + random.gauss(0, 0.2)

    if anomaly_type is None:
        for _ in range(n_readings):
            drift = (optimal_temp_c - current_temp) * 0.15
            noise = random.gauss(0, 0.25)
            current_temp += drift + noise
            readings.append(round(current_temp, 2))
        return readings

    if anomaly_type == "cooling_failure":
        failure_start = random.randint(2, 6)
        drift_rate = random.uniform(0.3, 0.8)
        for index in range(n_readings):
            if index < failure_start:
                drift = (optimal_temp_c - current_temp) * 0.15
                noise = random.gauss(0, 0.25)
            else:
                drift = drift_rate
                noise = random.gauss(0, 0.3)
            current_temp += drift + noise
            readings.append(round(current_temp, 2))
        return readings

    if anomaly_type == "door_breach":
        breach_point = random.randint(3, 8)
        spike = random.uniform(3.0, 8.0)
        for index in range(n_readings):
            if index == breach_point:
                current_temp += spike
            elif index > breach_point:
                drift = (optimal_temp_c - current_temp) * 0.08
                noise = random.gauss(0, 0.3)
                current_temp += drift + noise
            else:
                drift = (optimal_temp_c - current_temp) * 0.15
                noise = random.gauss(0, 0.25)
                current_temp += drift + noise
            readings.append(round(current_temp, 2))
        return readings

    if anomaly_type == "sensor_drift":
        drift_direction = random.choice([1, -1])
        drift_rate = random.uniform(0.1, 0.25)
        for index in range(n_readings):
            systematic_drift = drift_direction * drift_rate * index / n_readings
            noise = random.gauss(0, 0.3)
            reading = optimal_temp_c + systematic_drift + noise
            readings.append(round(reading, 2))
        return readings

    if anomaly_type == "external_heat_soak":
        elevation = random.uniform(1.5, 4.0)
        for _ in range(n_readings):
            target = optimal_temp_c + elevation
            drift = (target - current_temp) * 0.1
            noise = random.gauss(0, 0.4)
            current_temp += drift + noise
            readings.append(round(current_temp, 2))
        return readings

    if anomaly_type == "intermittent_fault":
        for _ in range(n_readings):
            drift = (optimal_temp_c - current_temp) * 0.15
            noise = random.gauss(0, 0.25)
            if random.random() < 0.25:
                noise += random.gauss(2.0, 1.0)
            current_temp += drift + noise
            readings.append(round(current_temp, 2))
        return readings

    return readings


def compute_anomaly_features(
    readings: list[float],
    optimal_temp_c: float,
    max_variation: float,
    is_anomaly: bool,
    anomaly_type: str | None = None,
) -> dict[str, Any]:
    mean_temp = sum(readings) / len(readings)
    std_temp = (sum((reading - mean_temp) ** 2 for reading in readings) / len(readings)) ** 0.5
    deviations = [abs(reading - optimal_temp_c) for reading in readings]
    mean_deviation = sum(deviations) / len(deviations)
    normalized_deviation = mean_deviation / (max_variation + 1e-6)
    z_scores = [abs(reading - mean_temp) / (std_temp + 1e-6) for reading in readings]
    max_z = max(z_scores)
    breach_count = sum(1 for reading in readings if abs(reading - optimal_temp_c) > max_variation)
    anomaly_score = min(0.65 * min(normalized_deviation, 1.0) + 0.35 * min(std_temp / 2.0, 1.0), 1.0)

    n = len(readings)
    indices = list(range(n))
    mean_i = (n - 1) / 2
    mean_r = mean_temp
    numerator = sum((indices[i] - mean_i) * (readings[i] - mean_r) for i in range(n))
    denominator = sum((indices[i] - mean_i) ** 2 for i in range(n))
    temp_slope = numerator / (denominator + 1e-8)
    temp_slope_norm = round(temp_slope / (max_variation + 1e-8), 4)

    early_readings = readings[: n // 3]
    late_readings = readings[-(n // 3) :]
    early_mean = sum(early_readings) / len(early_readings)
    late_mean = sum(late_readings) / len(late_readings)
    mean_shift = round(late_mean - early_mean, 4)
    mean_shift_norm = round(mean_shift / (max_variation + 1e-8), 4)

    signed_devs = [reading - optimal_temp_c for reading in readings]
    cumulative_drift = round(sum(signed_devs) / n, 4)
    cumulative_drift_norm = round(cumulative_drift / (max_variation + 1e-8), 4)

    spike_threshold = 1.5 * max_variation
    spike_count = sum(1 for reading in readings if abs(reading - mean_temp) > spike_threshold)
    spike_rate = round(spike_count / n, 4)

    increasing_pairs = sum(1 for i in range(n - 1) if readings[i + 1] > readings[i])
    monotonicity = round(increasing_pairs / (n - 1), 4)
    monotonicity_deviation = round(abs(monotonicity - 0.5) * 2, 4)

    late_deviations = [abs(reading - optimal_temp_c) for reading in late_readings]
    late_mean_deviation = round(sum(late_deviations) / len(late_deviations), 4)
    late_deviation_norm = round(late_mean_deviation / (max_variation + 1e-8), 4)

    anomaly_flag = int(is_anomaly)
    if is_anomaly and anomaly_type:
        reason = f"Ground truth: {anomaly_type.replace('_', ' ')}"
    else:
        reason = "No anomaly detected"
    return {
        "temperature_c": round(mean_temp, 4),
        "rolling_mean": round(mean_temp, 4),
        "rolling_std": round(std_temp, 4),
        "deviation": round(mean_deviation, 4),
        "normalized_deviation": round(normalized_deviation, 4),
        "max_deviation": round(max(deviations), 4),
        "max_z_score": round(max_z, 4),
        "threshold_breach_count": breach_count,
        "anomaly_score": round(anomaly_score, 4),
        "temp_slope": temp_slope_norm,
        "mean_shift": mean_shift_norm,
        "cumulative_drift": cumulative_drift_norm,
        "spike_rate": spike_rate,
        "monotonicity_deviation": monotonicity_deviation,
        "late_deviation": late_deviation_norm,
        "anomaly_flag": anomaly_flag,
        "anomaly_type": anomaly_type or "normal",
        "anomaly_reason": reason,
    }


def compute_risk_score(
    weather_risk: float,
    delay_h: float,
    anomaly_score: float,
    anomaly_flag: int,
    truck_reliability: float,
    medication_criticality: str,
) -> float:
    criticality_weights = {"critical": 1.8, "high": 1.3, "medium": 0.9}
    weight = criticality_weights.get(medication_criticality, 1.0)
    base_risk = (
        0.30 * weather_risk
        + 0.25 * min(delay_h / 8.0, 1.0)
        + 0.20 * anomaly_score
        + 0.15 * (1.0 - truck_reliability)
        + 0.10 * min(delay_h / 10.0, 1.0)
    )
    if delay_h > 6 and weather_risk > 0.4:
        base_risk = max(base_risk, 0.55)
    if anomaly_flag == 1 and delay_h > 3:
        base_risk = max(base_risk, 0.45)
    return round(min(base_risk * weight, 1.0), 4)


def _risk_level(risk_score: float) -> str:
    if risk_score >= 0.70:
        return "CRITICAL"
    if risk_score >= 0.50:
        return "HIGH"
    if risk_score >= 0.30:
        return "MODERATE"
    return "SAFE"


def _product_profile(optimal_temp_c: float) -> str:
    if optimal_temp_c <= -15:
        return "frozen"
    if optimal_temp_c >= 20:
        return "ambient"
    return "standard"


def _energy_cost_kwh(distance_km: float, truck_type: dict[str, Any], weather_risk: float) -> float:
    base_rate = 0.18 if truck_type["temp_control"] else 0.11
    return round(distance_km * base_rate * (1.0 + weather_risk * 0.4), 4)


def _cargo_weight_kg(medication: dict[str, Any], truck_type: dict[str, Any]) -> int:
    base_ranges = {
        "critical": (60, 180),
        "high": (120, 420),
        "medium": (150, 650),
    }
    low, high = base_ranges.get(medication["criticality"], (80, 250))
    return int(min(random.randint(low, high), truck_type["capacity_kg"]))


def _route_label(origin: str, destination: str) -> str:
    return f"{origin} -> {destination}"


def _compatibility_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "temp_rolling_mean" not in out.columns and "rolling_mean" in out.columns:
        out["temp_rolling_mean"] = out["rolling_mean"]
    if "temp_rolling_std" not in out.columns and "rolling_std" in out.columns:
        out["temp_rolling_std"] = out["rolling_std"]
    if "normalized_dev" not in out.columns and "normalized_deviation" in out.columns:
        out["normalized_dev"] = out["normalized_deviation"]
    return out


def _apply_target_distribution_balancing(
    delay_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    unified_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_rows = len(unified_df)
    if n_rows == 0:
        return delay_df, risk_df, anomaly_df, unified_df

    desired_delay = int(round(0.20 * n_rows))
    current_delay = int(delay_df["delay_over_6h"].sum())
    if current_delay < desired_delay:
        promote_count = desired_delay - current_delay
        promote_ids = (
            delay_df.loc[delay_df["delay_over_6h"] == 0]
            .sort_values(["delay_probability", "delay_h"], ascending=False)
            .head(promote_count)["shipment_id"]
            .tolist()
        )
        new_delay_values = np.linspace(6.25, 11.5, num=max(promote_count, 1))
        for shipment_id, new_delay_h in zip(promote_ids, new_delay_values, strict=False):
            delay_df.loc[delay_df["shipment_id"] == shipment_id, "delay_h"] = round(float(new_delay_h), 4)
            delay_df.loc[delay_df["shipment_id"] == shipment_id, "delay_minutes"] = round(float(new_delay_h) * 60.0, 4)
            planned = float(delay_df.loc[delay_df["shipment_id"] == shipment_id, "planned_duration_h"].iloc[0])
            weather_risk = float(delay_df.loc[delay_df["shipment_id"] == shipment_id, "weather_risk"].iloc[0])
            reliability_gap = float(delay_df.loc[delay_df["shipment_id"] == shipment_id, "reliability_gap"].iloc[0])
            delay_df.loc[delay_df["shipment_id"] == shipment_id, "actual_duration_h"] = round(planned + float(new_delay_h), 4)
            delay_df.loc[delay_df["shipment_id"] == shipment_id, "delay_over_6h"] = 1
            delay_df.loc[delay_df["shipment_id"] == shipment_id, "delay_probability"] = round(
                min(0.55 + 0.30 * weather_risk + 0.20 * reliability_gap, 1.0), 4
            )

            unified_df.loc[unified_df["shipment_id"] == shipment_id, "delay_h"] = round(float(new_delay_h), 4)
            unified_df.loc[unified_df["shipment_id"] == shipment_id, "delay_minutes"] = round(float(new_delay_h) * 60.0, 4)
            unified_df.loc[unified_df["shipment_id"] == shipment_id, "actual_duration_h"] = round(planned + float(new_delay_h), 4)
            unified_df.loc[unified_df["shipment_id"] == shipment_id, "delay_over_6h"] = 1
            unified_df.loc[unified_df["shipment_id"] == shipment_id, "delay_probability"] = round(
                min(0.55 + 0.30 * weather_risk + 0.20 * reliability_gap, 1.0), 4
            )

            risk_df.loc[risk_df["shipment_id"] == shipment_id, "delay_h"] = round(float(new_delay_h), 4)
            risk_df.loc[risk_df["shipment_id"] == shipment_id, "actual_duration_h"] = round(planned + float(new_delay_h), 4)

    sorted_idx = unified_df.sort_values("risk_score").index.tolist()
    safe_count = int(round(0.40 * n_rows))
    moderate_count = int(round(0.30 * n_rows))
    high_count = int(round(0.20 * n_rows))
    critical_count = n_rows - safe_count - moderate_count - high_count
    risk_buckets = [
        ("SAFE", 0.08, 0.29, safe_count),
        ("MODERATE", 0.30, 0.49, moderate_count),
        ("HIGH", 0.50, 0.69, high_count),
        ("CRITICAL", 0.70, 0.95, critical_count),
    ]
    cursor = 0
    for risk_label, lower, upper, bucket_size in risk_buckets:
        bucket_idx = sorted_idx[cursor : cursor + bucket_size]
        cursor += bucket_size
        if not bucket_idx:
            continue
        bucket_scores = np.linspace(lower, upper, num=len(bucket_idx))
        unified_df.loc[bucket_idx, "risk_level"] = risk_label
        unified_df.loc[bucket_idx, "risk_category"] = risk_label
        unified_df.loc[bucket_idx, "risk_score"] = np.round(bucket_scores, 4)
        unified_df.loc[bucket_idx, "viability_score"] = np.round(1.0 - bucket_scores, 4)
        unified_df.loc[bucket_idx, "spoilage_flag"] = int(risk_label == "CRITICAL")

    risk_lookup = unified_df.set_index("shipment_id")[["risk_score", "risk_level", "risk_category", "viability_score", "spoilage_flag", "delay_h", "actual_duration_h", "delay_probability", "anomaly_score", "excursion_rate"]]
    for shipment_id, values in risk_lookup.iterrows():
        mask = risk_df["shipment_id"] == shipment_id
        if not mask.any():
            continue
        risk_df.loc[mask, "risk_score"] = values["risk_score"]
        risk_df.loc[mask, "risk_level"] = values["risk_level"]
        risk_df.loc[mask, "viability_score"] = values["viability_score"]
        risk_df.loc[mask, "spoilage_flag"] = int(values["spoilage_flag"])
        risk_df.loc[mask, "spoiled"] = int(values["spoilage_flag"])
        risk_df.loc[mask, "delay_h"] = values["delay_h"]
        risk_df.loc[mask, "actual_duration_h"] = values["actual_duration_h"]
        risk_df.loc[mask, "anomaly_score"] = values["anomaly_score"]
        risk_df.loc[mask, "excursion_rate"] = values["excursion_rate"]
        risk_df.loc[mask, "thermal_stability"] = max(0.0, 1.0 - float(values["anomaly_score"]))

    return delay_df, risk_df, anomaly_df, unified_df


def generate_all_datasets(
    n_shipments: int = 2000,
    output_dir: str = "data/processed",
    random_seed: int = 42,
    persist: bool = True,
) -> pd.DataFrame:
    random.seed(random_seed)
    os.makedirs(output_dir, exist_ok=True)
    base_date = datetime(2024, 1, 1)
    truck_counter = 1000

    routing_rows: list[dict[str, Any]] = []
    delay_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    anomaly_rows: list[dict[str, Any]] = []
    unified_rows: list[dict[str, Any]] = []

    for index in range(n_shipments):
        origin, destination, road_km = random.choice(ALL_ROUTES)
        actual_km = round(road_km * random.uniform(0.95, 1.08), 4)

        medication = random.choice(MEDICATION_TYPES)
        truck_type = random.choice(TRUCK_TYPES)
        if medication["criticality"] == "critical" and not truck_type["temp_control"]:
            truck_type = TRUCK_TYPES[0]

        shipment_date = base_date + timedelta(days=random.randint(0, 364))
        month = shipment_date.month
        weather_risk = get_weather_risk(month, origin, destination, actual_km)
        ext_temp = round(SEASONAL_PROFILES[month][0] + random.gauss(0, 3), 4)

        origin_meta = FRENCH_CITIES[origin]
        destination_meta = FRENCH_CITIES[destination]
        traffic_factor = max(origin_meta["traffic_factor"], destination_meta["traffic_factor"])
        planned_h, actual_h, delay_h = compute_delay(actual_km, weather_risk, traffic_factor, month)
        delay_minutes = round(delay_h * 60.0, 4)

        anomaly_ground_truth = assign_anomaly_ground_truth(
            weather_risk,
            truck_type["reliability"],
            medication["criticality"],
            month,
            actual_km,
        )

        readings = generate_iot_readings(
            medication["optimal_temp_c"],
            medication["max_variation"],
            actual_h,
            weather_risk,
            truck_type["reliability"],
            anomaly_type=anomaly_ground_truth["anomaly_type"],
            n_readings=12,
        )
        anomaly_features = compute_anomaly_features(
            readings,
            medication["optimal_temp_c"],
            medication["max_variation"],
            is_anomaly=anomaly_ground_truth["is_anomaly"],
            anomaly_type=anomaly_ground_truth["anomaly_type"],
        )

        risk_score = compute_risk_score(
            weather_risk,
            delay_h,
            anomaly_features["anomaly_score"],
            anomaly_features["anomaly_flag"],
            truck_type["reliability"],
            medication["criticality"],
        )
        viability_score = round(max(0.0, 1.0 - risk_score), 4)

        normalized_dist = actual_km / 930.0
        normalized_time = planned_h / 12.0
        edge_risk_weight = round(
            0.45 * normalized_time + 0.40 * weather_risk + 0.15 * (1 - truck_type["reliability"]),
            4,
        )
        route_score = round(
            0.45 * normalized_time + 0.40 * weather_risk + 0.15 * normalized_dist,
            4,
        )
        if route_score < 0.30:
            plan_quality = "good"
        elif route_score > 0.55:
            plan_quality = "poor"
        else:
            plan_quality = "acceptable"

        delay_probability = round(
            min(
                0.40 * min(delay_h / 8.0, 1.0)
                + 0.35 * weather_risk
                + 0.25 * (1 - truck_type["reliability"]),
                1.0,
            ),
            4,
        )

        shipment_id = f"FR-SHP-{index:05d}"
        truck_id = f"FR-TRUCK-{truck_counter + index:04d}"
        medication_idx = MEDICATION_INDEX[medication["code"]]
        origin_enc = CITY_INDEX[origin]
        dest_enc = CITY_INDEX[destination]
        cargo_weight_kg = _cargo_weight_kg(medication, truck_type)
        excursion_rate = round(anomaly_features["threshold_breach_count"] / 12.0, 4)
        severe_weather = int(weather_risk >= 0.35)
        temperature_range = round(max(readings) - min(readings), 4)
        refrigeration_stability_score = round(1.0 - anomaly_features["anomaly_score"], 4)
        energy_cost_kwh = _energy_cost_kwh(actual_km, truck_type, weather_risk)
        route_label = _route_label(origin, destination)
        risk_level = _risk_level(risk_score)
        spoilage_flag = int(risk_score >= 0.70)
        product_profile = _product_profile(medication["optimal_temp_c"])

        routing_rows.append(
            {
                "shipment_id": shipment_id,
                "truck_id": truck_id,
                "origin": origin,
                "destination": destination,
                "origin_region": origin_meta["region"],
                "destination_region": destination_meta["region"],
                "origin_site_type": origin_meta["site_type"],
                "destination_site_type": destination_meta["site_type"],
                "distance_km": actual_km,
                "planned_duration_h": planned_h,
                "weather_risk": weather_risk,
                "customs_risk": 0.0,
                "airline_reliability": truck_type["reliability"],
                "truck_type": truck_type["label"],
                "temp_controlled": int(truck_type["temp_control"]),
                "cargo_weight_kg": cargo_weight_kg,
                "edge_risk_weight": edge_risk_weight,
                "route_score": route_score,
                "route_label": route_label,
                "transport_mode": "Truck (road)",
                "month": month,
                "season_desc": SEASONAL_PROFILES[month][2],
                "pkg_enc": medication_idx,
                "sample_enc": medication["code"],
                "origin_enc": origin_enc,
                "dest_enc": dest_enc,
                "flight_connections": 0,
            }
        )

        delay_rows.append(
            {
                "shipment_id": shipment_id,
                "truck_id": truck_id,
                "origin": origin,
                "destination": destination,
                "distance_km": actual_km,
                "distance_per_hour": round(actual_km / max(actual_h, 1e-6), 4),
                "route_complexity": round(weather_risk + (1 - truck_type["reliability"]), 4),
                "risk_pressure": risk_score,
                "reliability_gap": round(1 - truck_type["reliability"], 4),
                "winter_peak_flag": int(month in [12, 1, 2]),
                "month_sin": round(math.sin(2 * math.pi * month / 12.0), 6),
                "month_cos": round(math.cos(2 * math.pi * month / 12.0), 6),
                "weather_risk": weather_risk,
                "traffic_factor": traffic_factor,
                "planned_duration_h": planned_h,
                "actual_duration_h": actual_h,
                "delay_minutes": delay_minutes,
                "delay_h": delay_h,
                "delay_over_6h": int(delay_h > 6.0),
                "delay_probability": delay_probability,
                "flight_connections": 0,
                "pkg_enc": medication_idx,
                "sample_enc": medication_idx,
                "origin_enc": origin_enc,
                "dest_enc": dest_enc,
                "severe_weather": severe_weather,
                "customs_risk": 0.0,
                "airline_reliability": truck_type["reliability"],
                "month": month,
            }
        )

        risk_rows.append(
            {
                "shipment_id": shipment_id,
                "truck_id": truck_id,
                "origin": origin,
                "destination": destination,
                "route_distance_km": actual_km,
                "distance_km": actual_km,
                "flight_connections": 0,
                "planned_duration_h": planned_h,
                "actual_duration_h": actual_h,
                "delay_h": delay_h,
                "weather_risk": weather_risk,
                "external_temp_c": ext_temp,
                "customs_risk": 0.0,
                "airline_reliability": truck_type["reliability"],
                "truck_type": truck_type["label"],
                "medication_type": medication["name"],
                "medication_code": medication["code"],
                "medication_criticality": medication["criticality"],
                "optimal_temp_c": medication["optimal_temp_c"],
                "max_temp_variation": medication["max_variation"],
                "anomaly_score": anomaly_features["anomaly_score"],
                "excursion_rate": excursion_rate,
                "thermal_stability": refrigeration_stability_score,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "viability_score": viability_score,
                "spoilage_flag": spoilage_flag,
                "spoiled": spoilage_flag,
                "pkg_enc": medication_idx,
                "sample_enc": medication_idx,
                "origin_enc": origin_enc,
                "dest_enc": dest_enc,
                "month": month,
                "severe_weather": severe_weather,
                "temp_mean": anomaly_features["temperature_c"],
                "temp_std": anomaly_features["rolling_std"],
                "temp_range": temperature_range,
            }
        )

        anomaly_rows.append(
            {
                "shipment_id": shipment_id,
                "truck_id": truck_id,
                "origin": origin,
                "destination": destination,
                "medication_code": medication["code"],
                "optimal_temp_c": medication["optimal_temp_c"],
                "max_variation_c": medication["max_variation"],
                "external_temp_c": ext_temp,
                "cargo_weight_kg": cargo_weight_kg,
                "duration_h": actual_h,
                "temperature_c": anomaly_features["temperature_c"],
                "rolling_mean": anomaly_features["rolling_mean"],
                "rolling_std": anomaly_features["rolling_std"],
                "deviation": anomaly_features["deviation"],
                "normalized_deviation": anomaly_features["normalized_deviation"],
                "max_deviation": anomaly_features["max_deviation"],
                "max_z_score": anomaly_features["max_z_score"],
                "threshold_breach_count": anomaly_features["threshold_breach_count"],
                "anomaly_score": anomaly_features["anomaly_score"],
                "temp_slope": anomaly_features["temp_slope"],
                "mean_shift": anomaly_features["mean_shift"],
                "cumulative_drift": anomaly_features["cumulative_drift"],
                "spike_rate": anomaly_features["spike_rate"],
                "monotonicity_deviation": anomaly_features["monotonicity_deviation"],
                "late_deviation": anomaly_features["late_deviation"],
                "anomaly_flag": anomaly_features["anomaly_flag"],
                "anomaly_type": anomaly_features["anomaly_type"],
                "anomaly_reason": anomaly_features["anomaly_reason"],
                "refrigeration_stability_score": refrigeration_stability_score,
                "excursion": anomaly_features["anomaly_flag"],
                "product_profile": product_profile,
            }
        )

        unified_rows.append(
            {
                "shipment_id": shipment_id,
                "truck_id": truck_id,
                "route_id": f"{origin}-{destination}",
                "route_label": route_label,
                "origin": origin,
                "destination": destination,
                "origin_region": origin_meta["region"],
                "destination_region": destination_meta["region"],
                "transport_mode": "Truck (road)",
                "shipment_date": shipment_date.date().isoformat(),
                "month": month,
                "medication_type": medication["name"],
                "medication_code": medication["code"],
                "medication_criticality": medication["criticality"],
                "optimal_temp_c": medication["optimal_temp_c"],
                "cargo_weight_kg": cargo_weight_kg,
                "truck_type": truck_type["label"],
                "temp_controlled": int(truck_type["temp_control"]),
                "distance_km": actual_km,
                "planned_duration_h": planned_h,
                "actual_duration_h": actual_h,
                "energy_cost_kwh": energy_cost_kwh,
                "plan_quality": plan_quality,
                "delay_h": delay_h,
                "delay_minutes": delay_minutes,
                "delay_over_6h": int(delay_h > 6.0),
                "delay_probability": delay_probability,
                "weather_risk": weather_risk,
                "external_temp_c": ext_temp,
                "season_desc": SEASONAL_PROFILES[month][2],
                "temperature_c": anomaly_features["temperature_c"],
                "rolling_mean": anomaly_features["rolling_mean"],
                "rolling_std": anomaly_features["rolling_std"],
                "deviation": anomaly_features["deviation"],
                "normalized_deviation": anomaly_features["normalized_deviation"],
                "temp_slope": anomaly_features["temp_slope"],
                "mean_shift": anomaly_features["mean_shift"],
                "cumulative_drift": anomaly_features["cumulative_drift"],
                "spike_rate": anomaly_features["spike_rate"],
                "monotonicity_deviation": anomaly_features["monotonicity_deviation"],
                "late_deviation": anomaly_features["late_deviation"],
                "anomaly_score": anomaly_features["anomaly_score"],
                "anomaly_flag": anomaly_features["anomaly_flag"],
                "anomaly_type": anomaly_features["anomaly_type"],
                "anomaly_reason": anomaly_features["anomaly_reason"],
                "refrigeration_stability_score": refrigeration_stability_score,
                "excursion_rate": excursion_rate,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "risk_category": risk_level,
                "viability_score": viability_score,
                "spoilage_flag": spoilage_flag,
                "airline_reliability": truck_type["reliability"],
                "customs_risk": 0.0,
                "route_score": route_score,
                "edge_risk_weight": edge_risk_weight,
                "flight_connections": 0,
                "origin_enc": origin_enc,
                "dest_enc": dest_enc,
                "pkg_enc": medication_idx,
                "sample_enc": medication_idx,
                "severe_weather": severe_weather,
                "temp_mean": anomaly_features["temperature_c"],
                "temp_std": anomaly_features["rolling_std"],
                "temp_range": temperature_range,
            }
        )

    routing_df = pd.DataFrame(routing_rows)
    delay_df = pd.DataFrame(delay_rows)
    risk_df = pd.DataFrame(risk_rows)
    anomaly_df = _compatibility_columns(pd.DataFrame(anomaly_rows))
    unified_df = _compatibility_columns(pd.DataFrame(unified_rows))
    delay_df, risk_df, anomaly_df, unified_df = _apply_target_distribution_balancing(delay_df, risk_df, anomaly_df, unified_df)

    if persist:
        output_path = Path(output_dir)
        routing_df.to_csv(output_path / "features_routing.csv", index=False)
        delay_df.to_csv(output_path / "features_delay.csv", index=False)
        risk_df.to_csv(output_path / "features_risk.csv", index=False)
        anomaly_df.to_csv(output_path / "features_anomaly.csv", index=False)
        unified_df.to_csv(output_path / "unified_shipments.csv", index=False)

    risk_distribution = unified_df["risk_level"].value_counts().to_dict()
    anomaly_count = int(unified_df["anomaly_flag"].sum())
    critical_delay_count = int((unified_df["delay_h"] > 6.0).sum())
    print(f"Generated {len(unified_df)} shipments across {unified_df['route_id'].nunique()} unique routes.")
    print(f"Risk level distribution: {risk_distribution}")
    print("Risk distribution (normalized):", unified_df["risk_level"].value_counts(normalize=True).round(4).to_dict())
    print("Anomaly distribution:", unified_df["anomaly_flag"].value_counts(normalize=True).round(4).to_dict())
    print("Delay>6h distribution:", unified_df["delay_over_6h"].value_counts(normalize=True).round(4).to_dict())
    corr, _ = pointbiserialr(anomaly_df["anomaly_flag"], anomaly_df["anomaly_score"])
    print(f"Correlation anomaly_score <-> anomaly_flag: {corr:.3f}")
    print("  (target: 0.40-0.70, above 0.85 = circular label problem)")
    print("Mean anomaly_score by anomaly_type:")
    print(anomaly_df.groupby("anomaly_type")["anomaly_score"].mean().sort_values(ascending=False).to_string())
    print()
    print("This should show intermittent_fault with LOWER score")
    print("than cooling_failure - if all types have similar scores,")
    print("the features are not capturing the anomaly structure.")
    print(f"Anomaly events: {anomaly_count} ({anomaly_count / max(len(unified_df), 1):.1%})")
    print(f"Critical delays: {critical_delay_count} ({critical_delay_count / max(len(unified_df), 1):.1%})")
    print(f"Mean risk score: {unified_df['risk_score'].mean():.4f}")
    print(f"Max distance: {unified_df['distance_km'].max():.1f} km")
    print("All routes are truck-only within France.")
    return unified_df


def build_synthetic_shipment_profiles(
    n_shipments: int = 2000,
    random_seed: int = 42,
    augmentation_strength: float = 0.0,
) -> pd.DataFrame:
    _ = SyntheticGenerationConfig(n_shipments=n_shipments, random_seed=random_seed, augmentation_strength=augmentation_strength)
    return generate_all_datasets(
        n_shipments=n_shipments,
        output_dir="data/processed",
        random_seed=random_seed,
        persist=False,
    )


if __name__ == "__main__":
    generate_all_datasets()
