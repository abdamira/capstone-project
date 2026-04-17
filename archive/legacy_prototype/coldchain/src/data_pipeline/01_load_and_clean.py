"""
01_load_and_clean.py
====================
Step 1 & 2 — Load, Merge, and Clean All Datasets

Datasets expected in data/raw/:
  - vaccine_temp_logs.csv      (Nature vaccine cold-chain dataset)
  - iot_nab_temp.csv           (NAB IoT sensor anomaly dataset)
  - flight_delays.csv          (Kaggle flight delay dataset)

If the files are not present, realistic mock data is generated automatically
so the pipeline always runs end-to-end.

Run:
    python src/data_pipeline/01_load_and_clean.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent.parent
RAW_DIR   = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# ── Display helpers ───────────────────────────────────────────────────────────
SEP  = "=" * 65
SEP2 = "-" * 65

def section(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")

def subsection(title):
    print(f"\n{SEP2}\n  {title}\n{SEP2}")

def df_overview(df, name):
    """Full overview: shape, dtypes, nulls, head, describe."""
    section(f"OVERVIEW — {name}")
    print(f"\n  Shape: {df.shape[0]:,} rows  x  {df.shape[1]} columns")
    print(f"\n  {'Column':>28}   {'Dtype':<14}  {'Non-Null':>10}  {'Null%':>7}")
    print("  " + "-" * 62)
    for col in df.columns:
        n_null = df[col].isna().sum()
        pct    = n_null / len(df) * 100
        print(f"  {col:>28}   {str(df[col].dtype):<14}  "
              f"{df[col].notna().sum():>10,}  {pct:>6.1f}%")
    print(f"\n  ── Head ──")
    print(df.head(3).to_string())
    print(f"\n  ── Descriptive Statistics ──")
    print(df.describe(include="all").round(3).to_string())

def missing_report(df, name):
    m = df.isnull().sum()
    m = m[m > 0].sort_values(ascending=False)
    if m.empty:
        print(f"  ✓ No missing values in [{name}]")
    else:
        print(f"\n  Missing values in [{name}]:")
        for col, n in m.items():
            print(f"    {col:>30} : {n:>6,}  ({n/len(df)*100:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — LOAD DATASETS
# ══════════════════════════════════════════════════════════════════════════════

section("STEP 1 — LOADING DATASETS")

# ── 1A. Vaccine Temperature Logs ──────────────────────────────────────────────
# Real dataset: https://www.nature.com/articles/s41597-022-01167-y
# Columns: timestamp, temperature_c, humidity_pct, sensor_id,
#          shipment_id, packaging_type, location, excursion

subsection("1A — Vaccine Temperature Logs (Nature dataset)")
VACCINE_PATH = RAW_DIR / "vaccine_temp_logs.csv"

if VACCINE_PATH.exists():
    df_vaccine = pd.read_csv(VACCINE_PATH, low_memory=False)
    print(f"  ✓ Loaded {len(df_vaccine):,} rows from {VACCINE_PATH.name}")
else:
    print(f"  ⚠  Not found — using mock data.")
    print(f"     → Real file: nature.com/articles/s41597-022-01167-y")
    print(f"        Save as:  data/raw/vaccine_temp_logs.csv")
    np.random.seed(42)
    N          = 10_000
    n_ships    = 100
    ship_ids   = np.repeat([f"SHP-{i:03d}" for i in range(n_ships)],
                            N // n_ships)[:N]
    timestamps = pd.date_range("2023-01-01", periods=N, freq="15min")
    base       = -70.0
    temps      = base + np.cumsum(np.random.normal(0, 0.25, N))
    excursions = ((temps > -60) | (temps < -80)).astype(int)
    df_vaccine = pd.DataFrame({
        "timestamp":      timestamps,
        "temperature_c":  temps.round(2),
        "humidity_pct":   np.random.uniform(20, 60, N).round(1),
        "sensor_id":      np.random.choice(["SEN-01","SEN-02","SEN-03"], N),
        "shipment_id":    ship_ids,
        "packaging_type": np.random.choice(
                            ["dry_ice","gel_pack","liquid_n2"], N,
                            p=[0.60, 0.30, 0.10]),
        "location":       np.random.choice(
                            ["Paris","Frankfurt","New York","London"], N),
        "excursion":      excursions,
    })
    df_vaccine.to_csv(VACCINE_PATH, index=False)
    print(f"  ✓ Mock data saved → {VACCINE_PATH.name}")

df_overview(df_vaccine, "Vaccine Temperature Logs")


# ── 1B. IoT NAB Temperature Dataset ──────────────────────────────────────────
# Real dataset: github.com/numenta/NAB → machine_temperature_system_failure.csv
# Columns: timestamp, value, anomaly_label

subsection("1B — IoT NAB Temperature Dataset")
NAB_PATH = RAW_DIR / "iot_nab_temp.csv"

if NAB_PATH.exists():
    df_nab = pd.read_csv(NAB_PATH, low_memory=False)
    print(f"  ✓ Loaded {len(df_nab):,} rows from {NAB_PATH.name}")
else:
    print(f"  ⚠  Not found — using mock data.")
    print(f"     → Real file: github.com/numenta/NAB/blob/master/data/"
          f"realKnownCause/machine_temperature_system_failure.csv")
    print(f"        Save as:  data/raw/iot_nab_temp.csv")
    np.random.seed(7)
    N    = 22_695
    ts   = pd.date_range("2013-12-02 21:15", periods=N, freq="5min")
    val  = 70.0 + np.cumsum(np.random.normal(0, 0.15, N))
    anom = np.zeros(N, dtype=int)
    for start, length in [(3000,80),(9000,100),(18000,150)]:
        val[start:start+length]  += np.random.uniform(20, 50, length)
        anom[start:start+length]  = 1
    df_nab = pd.DataFrame({
        "timestamp":     ts,
        "value":         val.round(2),
        "anomaly_label": anom,
    })
    df_nab.to_csv(NAB_PATH, index=False)
    print(f"  ✓ Mock data saved → {NAB_PATH.name}")

df_overview(df_nab, "IoT NAB Temperature")


# ── 1C. Flight Delay Dataset ──────────────────────────────────────────────────
# Real dataset: kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023
# Columns: FlightDate, Origin, Dest, DepDelay, ArrDelay,
#          Carrier, Distance, WeatherDelay, CarrierDelay, ...

subsection("1C — Flight Delay Dataset")
FLIGHT_PATH = RAW_DIR / "flight_delays.csv"

NEEDED_COLS = [
    "FlightDate","Origin","Dest","DepDelay","ArrDelay",
    "Distance","Carrier","Cancelled","WeatherDelay",
    "NASDelay","CarrierDelay","LateAircraftDelay",
]

if FLIGHT_PATH.exists():
    available  = pd.read_csv(FLIGHT_PATH, nrows=0).columns.tolist()
    use_cols   = [c for c in NEEDED_COLS if c in available]
    df_flights = pd.read_csv(FLIGHT_PATH, usecols=use_cols, low_memory=False)
    print(f"  ✓ Loaded {len(df_flights):,} rows from {FLIGHT_PATH.name}")
else:
    print(f"  ⚠  Not found — using mock data.")
    print(f"     → Real file: kaggle.com/datasets/patrickzel/"
          f"flight-delay-and-cancellation-dataset-2019-2023")
    print(f"        Save as:  data/raw/flight_delays.csv")
    np.random.seed(13)
    N       = 15_000
    ORIGINS = ["CDG","LHR","FRA","AMS","JFK","BOS","ORD","YYZ"]
    DESTS   = ["JFK","BOS","ORD","GRU","SIN","NRT","YYZ","CDG"]
    dates   = pd.date_range("2023-01-01","2023-12-31", periods=N)
    dep     = np.random.exponential(12, N) - 3
    arr     = dep + np.random.normal(0, 5, N)
    df_flights = pd.DataFrame({
        "FlightDate":        dates.date,
        "Origin":            np.random.choice(ORIGINS, N),
        "Dest":              np.random.choice(DESTS,   N),
        "Carrier":           np.random.choice(["AA","DL","UA","LH","AF","BA"], N),
        "Distance":          np.random.randint(500, 12000, N),
        "DepDelay":          dep.round(1),
        "ArrDelay":          arr.round(1),
        "WeatherDelay":      np.where(np.random.random(N)<0.15,
                                      np.random.exponential(20,N), 0).round(1),
        "CarrierDelay":      np.where(np.random.random(N)<0.10,
                                      np.random.exponential(15,N), 0).round(1),
        "NASDelay":          np.where(np.random.random(N)<0.08,
                                      np.random.exponential(10,N), 0).round(1),
        "LateAircraftDelay": np.where(np.random.random(N)<0.12,
                                      np.random.exponential(18,N), 0).round(1),
        "Cancelled":         np.random.choice([0,1], N, p=[0.97,0.03]),
    })
    df_flights.to_csv(FLIGHT_PATH, index=False)
    print(f"  ✓ Mock data saved → {FLIGHT_PATH.name}")

df_overview(df_flights, "Flight Delays")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — DATA CLEANING
# ══════════════════════════════════════════════════════════════════════════════

section("STEP 2 — DATA CLEANING")

# ─────────────────────────────────────────────────────────────────────────────
#  2A. CLEAN VACCINE DATASET
# ─────────────────────────────────────────────────────────────────────────────

subsection("2A — Cleaning Vaccine Temperature Logs")
df_v = df_vaccine.copy()
print(f"  Starting shape: {df_v.shape}")

# 1. Standardize column names
df_v.columns = [c.strip().lower().replace(" ","_") for c in df_v.columns]

# 2. Parse & sort timestamps
df_v["timestamp"] = pd.to_datetime(df_v["timestamp"], errors="coerce")
n_bad = df_v["timestamp"].isna().sum()
if n_bad:
    print(f"  ⚠  Dropped {n_bad} rows with unparseable timestamps")
    df_v = df_v.dropna(subset=["timestamp"])
df_v = df_v.sort_values(["shipment_id","timestamp"]).reset_index(drop=True)

# 3. Check and handle missing values
missing_report(df_v, "vaccine")

#    temperature → forward-fill within each shipment (sensor dropout)
df_v["temperature_c"] = (
    df_v.groupby("shipment_id")["temperature_c"]
    .transform(lambda x: x.ffill().bfill())
)
#    humidity → fill with per-sensor median
if "humidity_pct" in df_v.columns:
    df_v["humidity_pct"] = (
        df_v.groupby("sensor_id")["humidity_pct"]
        .transform(lambda x: x.fillna(x.median()))
    )
#    categorical → fill with mode
for col in ["packaging_type","location","sensor_id"]:
    if col in df_v.columns and df_v[col].isna().any():
        df_v[col] = df_v[col].fillna(df_v[col].mode()[0])

# 4. Drop duplicates
n_before = len(df_v)
df_v.drop_duplicates(subset=["shipment_id","timestamp","sensor_id"],
                     inplace=True)
print(f"  Duplicates removed: {n_before - len(df_v):,}")

# 5. Physically impossible temperature check
PHYS_MIN, PHYS_MAX = -200.0, 50.0
impossible = (df_v["temperature_c"] < PHYS_MIN) | (df_v["temperature_c"] > PHYS_MAX)
print(f"  Physically impossible temps: {impossible.sum():,}")
df_v["impossible_flag"] = impossible.astype(int)
df_v = df_v[~impossible].copy()

# 6. Safe-zone bounds per packaging type
SAFE_ZONES = {
    "dry_ice":   (-80, -60),
    "liquid_n2": (-196,-150),
    "gel_pack":  (2,    8),
    "ambient":   (15,   25),
}
df_v["t_min_safe"] = df_v["packaging_type"].map(
    lambda x: SAFE_ZONES.get(x, (-80,-60))[0])
df_v["t_max_safe"] = df_v["packaging_type"].map(
    lambda x: SAFE_ZONES.get(x, (-80,-60))[1])

# 7. Recompute excursion flag & cross-check with provided label
df_v["excursion_computed"] = (
    (df_v["temperature_c"] < df_v["t_min_safe"]) |
    (df_v["temperature_c"] > df_v["t_max_safe"])
).astype(int)

if "excursion" in df_v.columns:
    agree = (df_v["excursion"] == df_v["excursion_computed"]).mean()
    print(f"  Label agreement (provided vs computed): {agree:.1%}")
else:
    df_v["excursion"] = df_v["excursion_computed"]

# 8. Rolling features for anomaly detection
df_v["temp_rolling_mean"] = (
    df_v.groupby("shipment_id")["temperature_c"]
    .transform(lambda x: x.rolling(4, min_periods=1).mean())
).round(3)
df_v["temp_rolling_std"] = (
    df_v.groupby("shipment_id")["temperature_c"]
    .transform(lambda x: x.rolling(4, min_periods=1).std().fillna(0))
).round(3)
df_v["temp_diff"] = (
    df_v.groupby("shipment_id")["temperature_c"]
    .transform(lambda x: x.diff().fillna(0))
).round(3)
df_v["deviation"] = (
    df_v["temperature_c"] - (df_v["t_min_safe"] + df_v["t_max_safe"]) / 2
).abs().round(3)

# 9. Time features
df_v["hour"]        = df_v["timestamp"].dt.hour
df_v["day_of_week"] = df_v["timestamp"].dt.dayofweek
df_v["month"]       = df_v["timestamp"].dt.month
df_v["dataset_source"] = "vaccine"

print(f"\n  Final shape:    {df_v.shape}")
print(f"  Excursion rate: {df_v['excursion'].mean():.1%}")
print(f"  Shipments:      {df_v['shipment_id'].nunique()}")
print(f"  Date range:     {df_v['timestamp'].min().date()} → "
      f"{df_v['timestamp'].max().date()}")


# ─────────────────────────────────────────────────────────────────────────────
#  2B. CLEAN NAB DATASET
# ─────────────────────────────────────────────────────────────────────────────

subsection("2B — Cleaning IoT NAB Dataset")
df_n = df_nab.copy()
print(f"  Starting shape: {df_n.shape}")

# 1. Standardize names
df_n.columns = [c.strip().lower().replace(" ","_") for c in df_n.columns]

# 2. Rename to match schema
df_n.rename(columns={"value":"temperature_c",
                      "anomaly_label":"excursion"}, inplace=True)

# 3. Parse & sort timestamps
df_n["timestamp"] = pd.to_datetime(df_n["timestamp"], errors="coerce")
df_n = df_n.dropna(subset=["timestamp"])
df_n = df_n.sort_values("timestamp").reset_index(drop=True)

# 4. Missing values
missing_report(df_n, "NAB")
df_n["temperature_c"] = df_n["temperature_c"].ffill().bfill()

# 5. Duplicates
n_before = len(df_n)
df_n.drop_duplicates(subset=["timestamp"], inplace=True)
print(f"  Duplicates removed: {n_before - len(df_n):,}")

# 6. Sanity check
impossible = (df_n["temperature_c"] < -300) | (df_n["temperature_c"] > 200)
print(f"  Impossible temps: {impossible.sum():,}")
df_n = df_n[~impossible].copy()

# 7. Rolling & derived features
df_n["temp_rolling_mean"] = (
    df_n["temperature_c"].rolling(12, min_periods=1).mean().round(3)
)
df_n["temp_rolling_std"] = (
    df_n["temperature_c"].rolling(12, min_periods=1).std().fillna(0).round(3)
)
df_n["temp_diff"] = df_n["temperature_c"].diff().fillna(0).round(3)

# 8. Placeholder columns for schema alignment
df_n["shipment_id"]    = "NAB-MACHINE-01"
df_n["sensor_id"]      = "NAB-SEN"
df_n["packaging_type"] = "industrial"
df_n["hour"]           = df_n["timestamp"].dt.hour
df_n["day_of_week"]    = df_n["timestamp"].dt.dayofweek
df_n["month"]          = df_n["timestamp"].dt.month
df_n["dataset_source"] = "nab"

print(f"\n  Final shape:   {df_n.shape}")
print(f"  Anomaly rate:  {df_n['excursion'].mean():.1%}")


# ─────────────────────────────────────────────────────────────────────────────
#  2C. CLEAN FLIGHT DELAY DATASET
# ─────────────────────────────────────────────────────────────────────────────

subsection("2C — Cleaning Flight Delay Dataset")
df_f = df_flights.copy()
print(f"  Starting shape: {df_f.shape}")

# 1. Standardize names
df_f.columns = [c.strip().lower().replace(" ","_") for c in df_f.columns]

# 2. Parse date
df_f["flightdate"] = pd.to_datetime(df_f["flightdate"], errors="coerce")
df_f = df_f.dropna(subset=["flightdate"])
df_f = df_f.sort_values("flightdate").reset_index(drop=True)

# 3. Missing values
missing_report(df_f, "flights")
delay_cols = ["depdelay","arrdelay","weatherdelay",
              "nasdelay","carrierdelay","lateaircraftdelay"]
for col in delay_cols:
    if col in df_f.columns:
        df_f[col] = df_f[col].fillna(0)

# 4. Duplicates
n_before = len(df_f)
df_f.drop_duplicates(inplace=True)
print(f"  Duplicates removed: {n_before - len(df_f):,}")

# 5. Sanity clamp on delays (-60 min early → +24h late)
for col in ["depdelay","arrdelay"]:
    if col in df_f.columns:
        df_f[col] = df_f[col].clip(-60, 1440)

# 6. Derived features
if "depdelay" in df_f.columns:
    df_f["is_delayed"]    = (df_f["depdelay"] > 15).astype(int)
    df_f["total_delay_h"] = (df_f["depdelay"] / 60).round(2)
    df_f["delay_bucket"]  = pd.cut(
        df_f["depdelay"],
        bins=[-np.inf, 0, 15, 60, 180, np.inf],
        labels=["on-time","minor","moderate","severe","extreme"],
    )

# 7. Time features
df_f["month"]       = df_f["flightdate"].dt.month
df_f["day_of_week"] = df_f["flightdate"].dt.dayofweek
df_f["quarter"]     = df_f["flightdate"].dt.quarter

print(f"\n  Final shape:   {df_f.shape}")
if "is_delayed" in df_f.columns:
    print(f"  Delay rate:    {df_f['is_delayed'].mean():.1%}")
    print(f"  Avg delay:     {df_f['depdelay'].mean():.1f} min")
print(f"  Date range:    {df_f['flightdate'].min().date()} → "
      f"{df_f['flightdate'].max().date()}")


# ─────────────────────────────────────────────────────────────────────────────
#  2D. MERGE VACCINE + NAB → UNIFIED COLD-CHAIN DATASET
# ─────────────────────────────────────────────────────────────────────────────

subsection("2D — Merging Cold-Chain Datasets")

SHARED_COLS = [
    "timestamp","temperature_c","excursion",
    "shipment_id","sensor_id","packaging_type",
    "temp_rolling_mean","temp_rolling_std","temp_diff",
    "hour","day_of_week","month","dataset_source",
]

v_cols = [c for c in SHARED_COLS if c in df_v.columns]
n_cols = [c for c in SHARED_COLS if c in df_n.columns]

df_cold = pd.concat([df_v[v_cols], df_n[n_cols]], ignore_index=True)
df_cold = df_cold.sort_values(
    ["dataset_source","shipment_id","timestamp"]
).reset_index(drop=True)

print(f"  Combined shape: {df_cold.shape}")
for src, grp in df_cold.groupby("dataset_source"):
    print(f"    {src:<10} : {len(grp):>8,} rows  "
          f"| excursion rate: {grp['excursion'].mean():.1%}")
print(f"\n  Overall excursion rate: {df_cold['excursion'].mean():.1%}")


# ══════════════════════════════════════════════════════════════════════════════
#  SAVE CLEAN FILES
# ══════════════════════════════════════════════════════════════════════════════

section("SAVING CLEAN DATASETS")

df_v.to_csv(CLEAN_DIR / "vaccine_clean.csv",       index=False)
print(f"  ✓ vaccine_clean.csv         ({len(df_v):,} rows)")

df_n.to_csv(CLEAN_DIR / "nab_clean.csv",           index=False)
print(f"  ✓ nab_clean.csv             ({len(df_n):,} rows)")

df_f.to_csv(CLEAN_DIR / "flights_clean.csv",       index=False)
print(f"  ✓ flights_clean.csv         ({len(df_f):,} rows)")

df_cold.to_csv(CLEAN_DIR / "cold_chain_merged.csv",index=False)
print(f"  ✓ cold_chain_merged.csv     ({len(df_cold):,} rows)")


# ══════════════════════════════════════════════════════════════════════════════
#  FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

section("SUMMARY")
print(f"\n  {'Dataset':<24}  {'Rows':>9}  {'Anomaly/Delay Rate':>20}")
print(f"  {'-'*57}")
print(f"  {'Vaccine logs':<24}  {len(df_v):>9,}  "
      f"{'excursion: '+str(round(df_v['excursion'].mean()*100,1))+'%':>20}")
print(f"  {'NAB IoT':<24}  {len(df_n):>9,}  "
      f"{'excursion: '+str(round(df_n['excursion'].mean()*100,1))+'%':>20}")
if "is_delayed" in df_f.columns:
    print(f"  {'Flight delays':<24}  {len(df_f):>9,}  "
          f"{'delayed: '+str(round(df_f['is_delayed'].mean()*100,1))+'%':>20}")
print(f"  {'Cold-chain merged':<24}  {len(df_cold):>9,}  "
      f"{'excursion: '+str(round(df_cold['excursion'].mean()*100,1))+'%':>20}")

print(f"\n  All files saved to: data/clean/")
print(f"  Next step → run: python src/data_pipeline/02_eda.py\n")
