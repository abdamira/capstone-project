"""
preprocess.py
-------------
Cleans the shipment dataset and engineers features for all 4 AI modules.

Outputs:
    data/features_risk.csv      — for Module 1 (risk prediction)
    data/features_delay.csv     — for Module 2 (delay prediction)
    data/features_routing.csv   — for Module 3 (route optimizer)
    data/features_anomaly.csv   — for Module 4 (anomaly detection)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

DATA_DIR = Path(__file__).parent.parent.parent / "data"


def load_data():
    shipments = pd.read_csv(DATA_DIR / "shipments.csv")
    temp_logs  = pd.read_csv(DATA_DIR / "temperature_logs.csv")
    return shipments, temp_logs


def clean_shipments(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: handle missing values, fix types, remove outliers."""
    df = df.copy()

    # Drop any duplicates
    df.drop_duplicates(subset="shipment_id", inplace=True)

    # Cap extreme delays (99th percentile)
    delay_cap = df["delay_h"].quantile(0.99)
    df["delay_h"] = df["delay_h"].clip(upper=delay_cap)

    # Clamp risk scores
    df["weather_risk"]  = df["weather_risk"].clip(0, 1)
    df["customs_risk"]  = df["customs_risk"].clip(0, 1)

    # Encode categoricals
    le_pkg    = LabelEncoder()
    le_sample = LabelEncoder()
    le_origin = LabelEncoder()
    le_dest   = LabelEncoder()

    df["pkg_enc"]    = le_pkg.fit_transform(df["packaging_type"])
    df["sample_enc"] = le_sample.fit_transform(df["sample_type"])
    df["origin_enc"] = le_origin.fit_transform(df["origin"])
    df["dest_enc"]   = le_dest.fit_transform(df["destination"])

    # Save encoders for inference
    encoders_dir = DATA_DIR / "encoders"
    encoders_dir.mkdir(exist_ok=True)
    joblib.dump(le_pkg,    encoders_dir / "le_pkg.pkl")
    joblib.dump(le_sample, encoders_dir / "le_sample.pkl")
    joblib.dump(le_origin, encoders_dir / "le_origin.pkl")
    joblib.dump(le_dest,   encoders_dir / "le_dest.pkl")

    return df


def engineer_temp_features(temp_logs: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates per-shipment temperature statistics from IoT logs.
    Used to enrich the main shipment features.
    """
    agg = temp_logs.groupby("shipment_id").agg(
        temp_mean        =("temperature_c", "mean"),
        temp_std         =("temperature_c", "std"),
        temp_min         =("temperature_c", "min"),
        temp_max         =("temperature_c", "max"),
        excursion_count  =("excursion", "sum"),
        excursion_rate   =("excursion", "mean"),
        n_readings       =("temperature_c", "count"),
    ).reset_index()

    agg["temp_range"]      = agg["temp_max"] - agg["temp_min"]
    agg["has_excursion"]   = (agg["excursion_count"] > 0).astype(int)

    return agg.round(4)


def make_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Module 1 — Risk Prediction features."""
    cols = [
        "shipment_id",
        "distance_km", "flight_connections", "planned_duration_h", "actual_duration_h",
        "delay_h", "pkg_enc", "sample_enc", "origin_enc", "dest_enc",
        "weather_risk", "severe_weather", "customs_risk", "airline_reliability",
        "month",
        # temp aggregates (merged later)
        "temp_mean", "temp_std", "temp_range", "excursion_rate",
        "spoiled",   # label
    ]
    return df[[c for c in cols if c in df.columns]]


def make_delay_features(df: pd.DataFrame) -> pd.DataFrame:
    """Module 2 — Delay Prediction features."""
    cols = [
        "shipment_id",
        "distance_km", "flight_connections", "planned_duration_h",
        "pkg_enc", "sample_enc", "origin_enc", "dest_enc",
        "weather_risk", "severe_weather", "customs_risk", "airline_reliability",
        "month",
        "delay_h",   # target
    ]
    return df[[c for c in cols if c in df.columns]]


def make_routing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Module 3 — Route Optimizer edge weights."""
    cols = [
        "shipment_id", "origin", "destination",
        "distance_km", "flight_connections", "planned_duration_h",
        "weather_risk", "customs_risk", "airline_reliability",
        "pkg_enc", "sample_enc",
        # composite risk weight for graph edges
    ]
    sub = df[[c for c in cols if c in df.columns]].copy()
    # Risk weight = weighted combo of individual risks
    sub["edge_risk_weight"] = (
        sub["weather_risk"]  * 0.35 +
        sub["customs_risk"]  * 0.30 +
        (1 - sub["airline_reliability"]) * 0.35
    ).round(4)
    return sub


def make_anomaly_features(temp_logs: pd.DataFrame) -> pd.DataFrame:
    """
    Module 4 — Anomaly Detection.
    Returns per-reading features for the autoencoder / isolation forest.
    """
    df = temp_logs.copy()

    # Rolling stats (window = 8 readings = 2 hours)
    df = df.sort_values(["shipment_id", "reading_index"])
    df["temp_rolling_mean"] = (
        df.groupby("shipment_id")["temperature_c"]
        .transform(lambda x: x.rolling(8, min_periods=1).mean())
    ).round(3)
    df["temp_rolling_std"] = (
        df.groupby("shipment_id")["temperature_c"]
        .transform(lambda x: x.rolling(8, min_periods=1).std().fillna(0))
    ).round(3)

    # Deviation from allowed range midpoint
    df["range_midpoint"]  = (df["temp_min_allowed"] + df["temp_max_allowed"]) / 2
    df["deviation"]       = (df["temperature_c"] - df["range_midpoint"]).abs().round(3)
    df["allowed_halfwidth"]= (df["temp_max_allowed"] - df["temp_min_allowed"]) / 2
    df["normalized_dev"]  = (df["deviation"] / df["allowed_halfwidth"]).round(3)

    return df


if __name__ == "__main__":
    print("Loading data...")
    shipments, temp_logs = load_data()
    print(f"  Shipments:   {len(shipments):,}")
    print(f"  Temp logs:   {len(temp_logs):,}")

    print("Cleaning shipments...")
    shipments = clean_shipments(shipments)

    print("Engineering temperature features...")
    temp_feats = engineer_temp_features(temp_logs)
    shipments  = shipments.merge(temp_feats, on="shipment_id", how="left")

    print("Building feature sets...")
    make_risk_features(shipments).to_csv(DATA_DIR / "features_risk.csv", index=False)
    print("  ✓ features_risk.csv")

    make_delay_features(shipments).to_csv(DATA_DIR / "features_delay.csv", index=False)
    print("  ✓ features_delay.csv")

    make_routing_features(shipments).to_csv(DATA_DIR / "features_routing.csv", index=False)
    print("  ✓ features_routing.csv")

    make_anomaly_features(temp_logs).to_csv(DATA_DIR / "features_anomaly.csv", index=False)
    print("  ✓ features_anomaly.csv")

    print("\nPreprocessing complete.")
