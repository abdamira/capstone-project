"""
generate_synthetic.py
---------------------
Generates a realistic synthetic dataset of clinical trial sample shipments.
Each row = one shipment attempt.

Outputs:
    data/shipments.csv          — main shipment features + label
    data/temperature_logs.csv   — IoT temperature time-series per shipment
"""

import numpy as np
import pandas as pd
from pathlib import Path
import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

N_SHIPMENTS = 5000

# ── Route definitions ─────────────────────────────────────────────────────────
ROUTES = [
    {"origin": "Paris",     "destination": "New York",   "distance_km": 5837, "connections": 1, "base_duration_h": 10},
    {"origin": "London",    "destination": "Singapore",  "distance_km": 10841,"connections": 1, "base_duration_h": 14},
    {"origin": "Frankfurt", "destination": "Boston",     "distance_km": 6278, "connections": 1, "base_duration_h": 9},
    {"origin": "Amsterdam", "destination": "Chicago",    "distance_km": 7606, "connections": 2, "base_duration_h": 12},
    {"origin": "Zurich",    "destination": "Tokyo",      "distance_km": 9547, "connections": 2, "base_duration_h": 14},
    {"origin": "Paris",     "destination": "São Paulo",  "distance_km": 9105, "connections": 1, "base_duration_h": 12},
    {"origin": "Brussels",  "destination": "Toronto",    "distance_km": 6412, "connections": 1, "base_duration_h": 9},
    {"origin": "Milan",     "destination": "New York",   "distance_km": 6889, "connections": 1, "base_duration_h": 10},
]

PACKAGING_TYPES = {
    "dry_ice":   {"temp_range": (-80, -60), "failure_rate_base": 0.08},
    "liquid_n2": {"temp_range": (-196, -150),"failure_rate_base": 0.05},
    "gel_pack":  {"temp_range": (2, 8),      "failure_rate_base": 0.12},
    "ambient":   {"temp_range": (15, 25),    "failure_rate_base": 0.15},
}

SAMPLE_TYPES = ["cell_therapy", "gene_therapy", "biologic", "vaccine", "tissue"]


def generate_weather_risk():
    """Returns a weather risk score 0-1 and a flag for severe weather."""
    score = np.random.beta(2, 5)        # mostly low risk
    severe = 1 if score > 0.65 else 0
    return round(score, 3), severe


def generate_customs_risk(destination):
    """Some destinations have higher customs delay risk."""
    high_risk = ["Tokyo", "São Paulo", "Singapore"]
    base = 0.25 if destination in high_risk else 0.08
    return round(np.random.beta(2, 6) + base * np.random.random(), 3)


def compute_spoilage_label(row):
    """
    Realistic spoilage probability based on key risk factors.
    Returns binary label: 1 = spoiled, 0 = intact.
    """
    pkg = PACKAGING_TYPES[row["packaging_type"]]
    p = pkg["failure_rate_base"]
    p += row["weather_risk"] * 0.20
    p += row["customs_risk"] * 0.15
    p += (row["flight_connections"] - 1) * 0.05
    p += max(0, (row["actual_duration_h"] - row["planned_duration_h"]) / 24) * 0.10
    if row["sample_type"] in ["cell_therapy", "gene_therapy"]:
        p += 0.08   # most sensitive
    p = min(p, 0.95)
    return int(np.random.random() < p)


def generate_shipments():
    records = []
    for i in range(N_SHIPMENTS):
        route = random.choice(ROUTES)
        pkg_type = random.choice(list(PACKAGING_TYPES.keys()))
        sample_type = random.choice(SAMPLE_TYPES)
        weather_risk, severe_weather = generate_weather_risk()
        customs_risk = generate_customs_risk(route["destination"])

        # Actual duration = planned + random delay
        delay_h = np.random.exponential(1.5) * (1 + weather_risk + customs_risk)
        actual_duration = round(route["base_duration_h"] + delay_h, 2)

        # Airline reliability score (0=unreliable, 1=perfect)
        airline_reliability = round(np.random.beta(5, 2), 3)

        row = {
            "shipment_id":          f"SHP-{i:05d}",
            "origin":               route["origin"],
            "destination":          route["destination"],
            "distance_km":          route["distance_km"],
            "flight_connections":   route["connections"],
            "planned_duration_h":   route["base_duration_h"],
            "actual_duration_h":    actual_duration,
            "delay_h":              round(delay_h, 2),
            "packaging_type":       pkg_type,
            "sample_type":          sample_type,
            "weather_risk":         weather_risk,
            "severe_weather":       severe_weather,
            "customs_risk":         customs_risk,
            "airline_reliability":  airline_reliability,
            "month":                np.random.randint(1, 13),
        }
        row["spoiled"] = compute_spoilage_label(row)
        records.append(row)

    return pd.DataFrame(records)


def generate_temperature_logs(shipments_df):
    """
    Generates IoT temperature time-series for each shipment.
    Readings every 15 minutes for the duration of the shipment.
    Injects realistic excursions for ~15% of shipments.
    """
    logs = []
    for _, row in shipments_df.iterrows():
        pkg = PACKAGING_TYPES[row["packaging_type"]]
        t_min, t_max = pkg["temp_range"]
        t_nominal = (t_min + t_max) / 2
        n_readings = int(row["actual_duration_h"] * 4)   # every 15 min

        # Base temperature walk
        temps = [t_nominal]
        for _ in range(n_readings - 1):
            drift = np.random.normal(0, 0.5)
            temps.append(round(temps[-1] + drift, 2))

        # Inject excursion for spoiled shipments (80% chance)
        has_excursion = row["spoiled"] == 1 and np.random.random() < 0.80
        if has_excursion:
            excursion_start = np.random.randint(n_readings // 4, 3 * n_readings // 4)
            excursion_len = np.random.randint(4, 20)    # 1–5h
            spike = (t_max - t_min) * np.random.uniform(1.5, 3.0)
            for j in range(excursion_start, min(excursion_start + excursion_len, n_readings)):
                temps[j] = round(t_max + spike * np.random.random(), 2)

        for t_idx, temp in enumerate(temps):
            logs.append({
                "shipment_id": row["shipment_id"],
                "reading_index": t_idx,
                "time_h": round(t_idx * 0.25, 2),
                "temperature_c": temp,
                "temp_min_allowed": t_min,
                "temp_max_allowed": t_max,
                "excursion": int(temp < t_min or temp > t_max),
            })

    return pd.DataFrame(logs)


if __name__ == "__main__":
    out_dir = Path(__file__).parent.parent.parent / "data"
    out_dir.mkdir(exist_ok=True)

    print("Generating shipment records...")
    shipments = generate_shipments()
    shipments.to_csv(out_dir / "shipments.csv", index=False)
    print(f"  ✓ {len(shipments)} shipments saved → data/shipments.csv")
    print(f"  Spoilage rate: {shipments['spoiled'].mean():.1%}")

    print("Generating temperature logs...")
    temp_logs = generate_temperature_logs(shipments)
    temp_logs.to_csv(out_dir / "temperature_logs.csv", index=False)
    print(f"  ✓ {len(temp_logs):,} temperature readings saved → data/temperature_logs.csv")
    print(f"  Excursion rate: {temp_logs['excursion'].mean():.1%}")
