"""
fetch_weather.py
----------------
Fetches historical hourly weather data from Open-Meteo (free, no API key needed)
for a list of airport cities. Saves a weather_features.csv used in feature engineering.

Usage:
    python src/data_pipeline/fetch_weather.py
"""

import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import time

# ── City coordinates for our routes ──────────────────────────────────────────
CITIES = {
    "Paris":      (48.8566,  2.3522),
    "London":     (51.5074, -0.1278),
    "Frankfurt":  (50.1109,  8.6821),
    "Amsterdam":  (52.3676,  4.9041),
    "Zurich":     (47.3769,  8.5417),
    "Brussels":   (50.8503,  4.3517),
    "Milan":      (45.4642,  9.1900),
    "New York":   (40.7128, -74.0060),
    "Singapore":  (1.3521,  103.8198),
    "Boston":     (42.3601, -71.0589),
    "Chicago":    (41.8781, -87.6298),
    "Tokyo":      (35.6762, 139.6503),
    "São Paulo":  (-23.5505, -46.6333),
    "Toronto":    (43.6510, -79.3470),
}

BASE_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_city_weather(city: str, lat: float, lon: float, days_back: int = 30) -> pd.DataFrame:
    """
    Fetches hourly weather for the last `days_back` days for a given city.
    Returns a DataFrame with weather features.
    """
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days_back)

    params = {
        "latitude":  lat,
        "longitude": lon,
        "hourly": ",".join([
            "temperature_2m",
            "precipitation",
            "snowfall",
            "windspeed_10m",
            "visibility",
            "weathercode",
        ]),
        "start_date": str(start_date),
        "end_date":   str(end_date),
        "timezone":   "UTC",
    }

    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        hourly = data.get("hourly", {})
        df = pd.DataFrame(hourly)
        df["city"]      = city
        df["latitude"]  = lat
        df["longitude"] = lon

        # Derive a simple weather risk score (0–1)
        df["weather_risk_score"] = (
            (df["precipitation"].fillna(0) / 50).clip(0, 1) * 0.30 +
            (df["windspeed_10m"].fillna(0) / 100).clip(0, 1) * 0.25 +
            (df["snowfall"].fillna(0) / 10).clip(0, 1) * 0.25 +
            ((1000 - df["visibility"].fillna(1000)) / 1000).clip(0, 1) * 0.20
        ).round(3)

        return df

    except requests.RequestException as e:
        print(f"  ⚠ Failed to fetch weather for {city}: {e}")
        return pd.DataFrame()


def fetch_all_cities(days_back: int = 30) -> pd.DataFrame:
    all_dfs = []
    for city, (lat, lon) in CITIES.items():
        print(f"  Fetching {city}...")
        df = fetch_city_weather(city, lat, lon, days_back)
        if not df.empty:
            all_dfs.append(df)
        time.sleep(0.3)   # polite rate limit

    if not all_dfs:
        print("  No weather data fetched.")
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)


if __name__ == "__main__":
    out_dir = Path(__file__).parent.parent.parent / "data"
    out_dir.mkdir(exist_ok=True)

    print("Fetching weather data from Open-Meteo...")
    df = fetch_all_cities(days_back=90)

    if not df.empty:
        out_path = out_dir / "weather_features.csv"
        df.to_csv(out_path, index=False)
        print(f"  ✓ {len(df):,} hourly records saved → data/weather_features.csv")
        print(f"  Cities covered: {df['city'].nunique()}")
    else:
        print("  ✗ No data saved.")
