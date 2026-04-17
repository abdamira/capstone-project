from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from cold_chain_ai.data.catalog import ANOMALY_FEATURES
from cold_chain_ai.data.synthetic_shipments import FRENCH_CITIES, get_road_distance
from cold_chain_ai.data.unified_pipeline import get_operational_snapshot, get_truck_view
from cold_chain_ai.data.weather_api import WeatherService
from cold_chain_ai.models.anomaly_detector import AnomalyDetector
from cold_chain_ai.models.delay_estimator import DelayEstimator
from cold_chain_ai.models.risk_predictor import FEATURES as RISK_FEATURES
from cold_chain_ai.models.risk_predictor import RiskPredictor

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Install streamlit and run `streamlit run src/cold_chain_ai/api/dashboard_app.py`.") from exc


st.set_page_config(page_title="Cold-Chain AI", layout="wide", initial_sidebar_state="expanded")

ROLE_OPTIONS = [
    "🏥 Clinical Coordinator",
    "🚛 Supply Chain Manager",
    "📡 Logistics & IoT Monitor",
    "📊 Executive Overview",
]
RISK_STYLES = {
    "CRITICAL": ("#E63946", "#FFFFFF"),
    "HIGH": ("#F4A261", "#111827"),
    "MODERATE": ("#E9C46A", "#111827"),
    "SAFE": ("#2A9D8F", "#FFFFFF"),
}


def render_risk_badge(risk_level: str) -> str:
    background, foreground = RISK_STYLES.get(risk_level, ("#6B7280", "#FFFFFF"))
    return (
        f"<span style='background:{background};color:{foreground};padding:0.2rem 0.65rem;"
        "border-radius:999px;font-weight:700;font-size:0.85rem;'>"
        f"{risk_level}</span>"
    )


def _weather_emoji(code: int) -> str:
    if code in {0, 1}:
        return "☀️"
    if code in {2, 3}:
        return "⛅"
    if code in {45, 48}:
        return "🌫️"
    if 51 <= code <= 67:
        return "🌧️"
    if 71 <= code <= 77:
        return "❄️"
    if 80 <= code <= 82:
        return "🌦️"
    if 85 <= code <= 86:
        return "🌨️"
    if 95 <= code <= 99:
        return "⛈️"
    return "🌤️"


def render_weather_widget(weather_dict: dict[str, Any]) -> None:
    risk_pct = int(round(float(weather_dict.get("weather_risk_score", 0.0)) * 100))
    bar_color = "#2A9D8F" if risk_pct < 30 else "#E9C46A" if risk_pct < 50 else "#E63946"
    st.markdown(
        f"""
        <div style="border:1px solid #D1D5DB;border-radius:14px;padding:0.8rem;">
            <div style="font-weight:700">{_weather_emoji(int(weather_dict.get("weather_code", 0)))} {weather_dict.get("city", "Unknown")}</div>
            <div>{float(weather_dict.get("temperature_c", 0.0)):.1f}°C, {weather_dict.get("weather_description", "Unavailable")}</div>
            <div>Wind: {float(weather_dict.get("wind_kmh", 0.0)):.1f} km/h | Precip: {float(weather_dict.get("precipitation_mm", 0.0)):.1f} mm</div>
            <div style="margin-top:0.35rem;font-size:0.85rem;">Risk: {risk_pct}%</div>
            <div style="background:#E5E7EB;border-radius:999px;height:10px;">
                <div style="width:{risk_pct}%;background:{bar_color};height:10px;border-radius:999px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_risk_model() -> RiskPredictor:
    try:
        return RiskPredictor.load()
    except FileNotFoundError:
        return RiskPredictor.train_from_default_dataset()


@st.cache_resource
def get_anomaly_model() -> AnomalyDetector:
    try:
        return AnomalyDetector.load()
    except FileNotFoundError:
        return AnomalyDetector.train_from_default_dataset()


@st.cache_resource
def get_delay_model() -> DelayEstimator:
    try:
        return DelayEstimator.load()
    except FileNotFoundError:
        return DelayEstimator.train_from_default_dataset()


@st.cache_data
def load_operational_snapshot() -> pd.DataFrame:
    return get_operational_snapshot()


@st.cache_data
def load_real_anomaly_windows() -> pd.DataFrame:
    try:
        return pd.read_csv(ANOMALY_FEATURES.resolve())
    except Exception:
        return pd.DataFrame()


def _style_supply_chain(row: pd.Series) -> list[str]:
    styles = [""] * len(row)
    if "delay_h" in row.index:
        delay = float(row["delay_h"])
        styles[row.index.get_loc("delay_h")] = (
            "background-color:#D1FAE5;color:#065F46" if delay < 2
            else "background-color:#FEF3C7;color:#92400E" if delay <= 6
            else "background-color:#FEE2E2;color:#991B1B"
        )
    if "risk_level" in row.index:
        bg, fg = RISK_STYLES.get(str(row["risk_level"]), ("#6B7280", "#FFFFFF"))
        styles[row.index.get_loc("risk_level")] = f"background-color:{bg};color:{fg};font-weight:700"
    if "temp_controlled" in row.index:
        styles[row.index.get_loc("temp_controlled")] = (
            "background-color:#D1FAE5;color:#065F46;font-weight:700"
            if int(row["temp_controlled"]) == 1
            else "background-color:#FEE2E2;color:#991B1B;font-weight:700"
        )
    return styles


def _truck_timeline(row: pd.Series, points: int = 16) -> pd.DataFrame:
    steps = np.arange(points)
    mean = float(row["rolling_mean"])
    std = max(float(row["rolling_std"]), 0.1)
    baseline = np.sin(np.linspace(0, np.pi * 1.5, points)) * std
    drift = np.linspace(-0.15, 0.22, points)
    temp = mean + baseline + drift + float(row["deviation"]) * 0.04
    anomaly = np.clip(float(row["anomaly_score"]) + np.sin(steps / 2.3) * 0.07, 0.0, 1.0)
    return pd.DataFrame(
        {
            "step": steps,
            "temperature_c": temp,
            "rolling_mean": mean,
            "upper": mean + 2 * std,
            "lower": mean - 2 * std,
            "anomaly_score": anomaly,
        }
    )


def _format_delay(delay_h: float) -> str:
    hours = int(delay_h)
    minutes = int(round((delay_h % 1) * 60))
    return f"{hours}h {minutes}min"


def _explain_row(risk_model: RiskPredictor, row: pd.Series) -> dict[str, Any]:
    origin_enc = hash(str(row["origin"])) % 100
    dest_enc = hash(str(row["destination"])) % 100
    single_row = pd.DataFrame(
        [
            {
                "distance_km": row["distance_km"],
                "flight_connections": 0,
                "planned_duration_h": row["planned_duration_h"],
                "actual_duration_h": row["planned_duration_h"] + row["delay_h"],
                "delay_h": row["delay_h"],
                "pkg_enc": int(row.get("pkg_enc", 0)),
                "sample_enc": int(row.get("sample_enc", 0)),
                "origin_enc": origin_enc,
                "dest_enc": dest_enc,
                "weather_risk": row["weather_risk_live"],
                "severe_weather": int(row["weather_risk_live"] >= 0.65),
                "customs_risk": 0.0,
                "airline_reliability": row["airline_reliability"],
                "month": int(row.get("month", 1)),
                "temp_mean": row["rolling_mean"],
                "temp_std": row["rolling_std"],
                "temp_range": max(float(row["rolling_std"]) * 2.0, 0.1),
                "excursion_rate": min(float(row["anomaly_score"]) * 0.75, 1.0),
            }
        ],
        columns=RISK_FEATURES,
    )
    return risk_model.explain_prediction(single_row)


def _build_scenario_defaults(df: pd.DataFrame) -> dict[str, Any]:
    base = df.iloc[0] if not df.empty else pd.Series(dtype=object)
    numeric_defaults = {
        "distance_km": float(pd.to_numeric(df.get("distance_km", pd.Series([465])), errors="coerce").median() if "distance_km" in df.columns else 465.0),
        "planned_duration_h": float(pd.to_numeric(df.get("planned_duration_h", pd.Series([7.0])), errors="coerce").median() if "planned_duration_h" in df.columns else 7.0),
        "delay_h": float(pd.to_numeric(df.get("delay_h", pd.Series([1.5])), errors="coerce").median() if "delay_h" in df.columns else 1.5),
        "airline_reliability": float(pd.to_numeric(df.get("airline_reliability", pd.Series([0.9])), errors="coerce").median() if "airline_reliability" in df.columns else 0.9),
        "temperature_c": float(pd.to_numeric(df.get("temperature_c", pd.Series([4.0])), errors="coerce").median() if "temperature_c" in df.columns else 4.0),
        "rolling_mean": float(pd.to_numeric(df.get("rolling_mean", pd.Series([4.0])), errors="coerce").median() if "rolling_mean" in df.columns else 4.0),
        "rolling_std": float(pd.to_numeric(df.get("rolling_std", pd.Series([0.4])), errors="coerce").median() if "rolling_std" in df.columns else 0.4),
        "deviation": float(pd.to_numeric(df.get("deviation", pd.Series([0.2])), errors="coerce").median() if "deviation" in df.columns else 0.2),
        "normalized_deviation": float(pd.to_numeric(df.get("normalized_deviation", pd.Series([0.15])), errors="coerce").median() if "normalized_deviation" in df.columns else 0.15),
        "anomaly_score": float(pd.to_numeric(df.get("anomaly_score", pd.Series([0.2])), errors="coerce").median() if "anomaly_score" in df.columns else 0.2),
        "fa6_mean": float(pd.to_numeric(df.get("fa6_mean", pd.Series([0.05])), errors="coerce").median() if "fa6_mean" in df.columns else 0.05),
        "fa6_max": float(pd.to_numeric(df.get("fa6_max", pd.Series([0.1])), errors="coerce").median() if "fa6_max" in df.columns else 0.1),
        "stress_mean": float(pd.to_numeric(df.get("stress_mean", pd.Series([0.3])), errors="coerce").median() if "stress_mean" in df.columns else 0.3),
        "stress_max": float(pd.to_numeric(df.get("stress_max", pd.Series([0.6])), errors="coerce").median() if "stress_max" in df.columns else 0.6),
        "accel_mean": float(pd.to_numeric(df.get("accel_mean", pd.Series([0.03])), errors="coerce").median() if "accel_mean" in df.columns else 0.03),
        "accel_max": float(pd.to_numeric(df.get("accel_max", pd.Series([0.06])), errors="coerce").median() if "accel_max" in df.columns else 0.06),
        "month": int(pd.to_numeric(df.get("month", pd.Series([4])), errors="coerce").median() if "month" in df.columns else 4),
    }
    return {
        "origin": str(base.get("origin", "Paris")),
        "destination": str(base.get("destination", "Lyon")),
        "truck_type": str(base.get("truck_type", "Refrigerated Van")),
        "temp_controlled": int(base.get("temp_controlled", 1) or 1),
        **numeric_defaults,
    }


def _scenario_route_defaults(origin: str, destination: str, fallback_distance: float, fallback_duration: float) -> tuple[float, float, str]:
    if origin in FRENCH_CITIES and destination in FRENCH_CITIES and origin != destination:
        road_km = float(get_road_distance(origin, destination))
        base_speed = 75.0 if road_km > 200 else 60.0
        planned_h = road_km / base_speed
        if road_km > 450:
            planned_h += 0.75
        return round(road_km, 1), round(planned_h, 2), "Route defaults loaded from the France road network."
    return float(fallback_distance), float(fallback_duration), "Enter a valid France route to auto-fill distance and planned duration."


def render_scenario_sandbox(df: pd.DataFrame, risk_model: RiskPredictor) -> None:
    defaults = _build_scenario_defaults(df)
    anomaly_model = get_anomaly_model()
    delay_model = get_delay_model()
    city_options = sorted(FRENCH_CITIES.keys())

    with st.expander("Scenario Sandbox - test a fake shipment", expanded=False):
        st.caption("Create a synthetic shipment and inspect how the current models react before using the dashboard views.")
        with st.form("scenario-sandbox-form"):
            route_distance_default, route_duration_default, route_hint = _scenario_route_defaults(
                defaults["origin"],
                defaults["destination"],
                float(defaults["distance_km"]),
                float(defaults["planned_duration_h"]),
            )
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                origin = st.selectbox(
                    "Origin city",
                    city_options,
                    index=city_options.index(defaults["origin"]) if defaults["origin"] in city_options else 0,
                    key="scenario-origin",
                )
                delay_h = st.number_input("Delay (hours)", min_value=0.0, max_value=24.0, value=float(defaults["delay_h"]), step=0.5)
                reliability = st.slider("Truck reliability", min_value=0.5, max_value=0.99, value=float(defaults["airline_reliability"]), step=0.01)
                fa6_mean = st.slider("Temp excursion fraction", min_value=0.0, max_value=1.0, value=float(defaults["fa6_mean"]), step=0.01)
            with col_b:
                destination = st.selectbox(
                    "Destination city",
                    city_options,
                    index=city_options.index(defaults["destination"]) if defaults["destination"] in city_options else min(1, len(city_options) - 1),
                    key="scenario-destination",
                )
                temperature_c = st.number_input("Current temperature (C)", min_value=-50.0, max_value=50.0, value=float(defaults["temperature_c"]), step=0.1)
                rolling_std = st.number_input("Rolling std", min_value=0.0, max_value=10.0, value=float(defaults["rolling_std"]), step=0.05)
                stress_mean = st.number_input("Handling stress", min_value=0.0, max_value=5.0, value=float(defaults["stress_mean"]), step=0.05)
            with col_c:
                truck_type = st.text_input("Truck type", value=defaults["truck_type"])
                temp_controlled = st.checkbox("Temperature controlled", value=bool(defaults["temp_controlled"]))
                rolling_mean = st.number_input("Rolling mean (C)", min_value=-50.0, max_value=50.0, value=float(defaults["rolling_mean"]), step=0.1)
                normalized_deviation = st.slider("Normalized deviation", min_value=0.0, max_value=2.0, value=float(defaults["normalized_deviation"]), step=0.01)
                accel_max = st.number_input("Max vibration (g)", min_value=0.0, max_value=2.0, value=float(defaults["accel_max"]), step=0.005)
            auto_distance_preview, auto_duration_preview, route_hint = _scenario_route_defaults(
                origin,
                destination,
                float(route_distance_default),
                float(route_duration_default),
            )
            preview_a, preview_b = st.columns(2)
            preview_a.metric("Auto route distance", f"{auto_distance_preview:.1f} km")
            preview_b.metric("Auto planned duration", f"{auto_duration_preview:.2f} h")
            st.caption(route_hint)
            distance_km = st.number_input(
                "Distance override (km)",
                min_value=50.0,
                max_value=950.0,
                value=float(auto_distance_preview),
                step=10.0,
            )
            planned_duration_h = st.number_input(
                "Planned duration override (hours)",
                min_value=1.0,
                max_value=24.0,
                value=float(auto_duration_preview),
                step=0.5,
            )
            run_scenario = st.form_submit_button("Run scenario")

        if run_scenario:
            auto_distance_km, auto_duration_h, route_status = _scenario_route_defaults(origin, destination, distance_km, planned_duration_h)
            try:
                route_weather = WeatherService.get_route_weather(origin, destination)
            except Exception:
                route_weather = {
                    "origin": WeatherService._fallback_weather(origin),
                    "destination": WeatherService._fallback_weather(destination),
                    "combined_risk": 0.0,
                    "risk_description": "Weather data unavailable",
                }

            weather_risk_live = float(route_weather["combined_risk"])
            anomaly_row = {
                "temperature_c": temperature_c,
                "rolling_mean": rolling_mean,
                "rolling_std": rolling_std,
                "normalized_deviation": normalized_deviation,
                "max_z_score": max(normalized_deviation * 2.5, 0.1),
                "threshold_breach_count": int(round(fa6_mean * 12)),
                "fa6_mean": fa6_mean,
                "fa6_max": max(fa6_mean, min(fa6_mean + 0.08, 1.0)),
                "stress_mean": stress_mean,
                "stress_max": max(stress_mean, stress_mean + 0.25),
                "accel_mean": accel_max * 0.55,
                "accel_max": accel_max,
                "hum_mean": 55.0,
                "door_events": 1 if fa6_mean > 0.2 else 0,
                "hi_drop_rate": max(normalized_deviation * 0.0015, 0.0),
                "temp_slope": max((temperature_c - rolling_mean) / max(planned_duration_h, 1.0), 0.0),
                "mean_shift": temperature_c - rolling_mean,
                "cumulative_drift": (temperature_c - rolling_mean) * 0.6,
                "spike_rate": min(fa6_mean * 0.8, 1.0),
                "late_deviation": max(normalized_deviation * 0.9, 0.0),
                "anomaly_score": min(0.65 * normalized_deviation + 0.35 * min(rolling_std / 2.0, 1.0), 1.0),
            }
            anomaly_result = anomaly_model.predict_single(anomaly_row)

            scenario_row = pd.Series(
                {
                    "origin": origin,
                    "destination": destination,
                    "distance_km": distance_km,
                    "planned_duration_h": planned_duration_h,
                    "delay_h": delay_h,
                    "airline_reliability": reliability,
                    "weather_risk_live": weather_risk_live,
                    "weather_description": route_weather["risk_description"],
                    "rolling_mean": rolling_mean,
                    "rolling_std": rolling_std,
                    "deviation": abs(temperature_c - rolling_mean),
                    "normalized_deviation": normalized_deviation,
                    "anomaly_score": anomaly_result["anomaly_score"],
                    "anomaly_flag": anomaly_result["anomaly_flag"],
                    "anomaly_reason": anomaly_result["anomaly_reason"],
                    "route_id": f"{origin}-{destination}",
                    "truck_type": truck_type,
                    "temp_controlled": int(temp_controlled),
                    "month": defaults["month"],
                    "pkg_enc": 0,
                    "sample_enc": 0,
                    "temperature_c": temperature_c,
                    "fa6_mean": fa6_mean,
                    "stress_mean": stress_mean,
                }
            )

            risk_payload = pd.DataFrame(
                [
                    {
                        "distance_km": distance_km,
                        "flight_connections": 0,
                        "planned_duration_h": planned_duration_h,
                        "actual_duration_h": planned_duration_h + delay_h,
                        "delay_h": delay_h,
                        "pkg_enc": 0,
                        "sample_enc": 0,
                        "origin_enc": hash(origin) % 100,
                        "dest_enc": hash(destination) % 100,
                        "weather_risk": weather_risk_live,
                        "severe_weather": int(weather_risk_live >= 0.65),
                        "customs_risk": 0.0,
                        "airline_reliability": reliability,
                        "month": defaults["month"],
                        "temp_mean": rolling_mean,
                        "temp_std": rolling_std,
                        "temp_range": max(rolling_std * 2.0, 0.1),
                        "excursion_rate": min(anomaly_result["anomaly_score"] * 0.75, 1.0),
                    }
                ],
                columns=RISK_FEATURES,
            )
            risk_prediction = risk_model.predict(risk_payload)[0]
            risk_explanation = risk_model.explain_prediction(risk_payload)
            risk_summary = risk_model.get_risk_summary(risk_prediction.risk_score, risk_explanation)

            delay_payload = pd.DataFrame(
                [
                    {
                        "distance_km": distance_km,
                        "flight_connections": 0,
                        "planned_duration_h": planned_duration_h,
                        "pkg_enc": 0,
                        "sample_enc": 0,
                        "origin_enc": hash(origin) % 100,
                        "dest_enc": hash(destination) % 100,
                        "weather_risk": weather_risk_live,
                        "severe_weather": int(weather_risk_live >= 0.65),
                        "customs_risk": 0.0,
                        "airline_reliability": reliability,
                        "month": defaults["month"],
                    }
                ]
            )
            delay_prediction = delay_model.predict(delay_payload)[0]

            operational_risk = float(
                np.clip(
                    0.25 * weather_risk_live
                    + 0.20 * min(delay_prediction.delay_hours / 10.0, 1.0)
                    + 0.20 * anomaly_result["anomaly_score"]
                    + 0.15 * min(fa6_mean * 5.0, 1.0)
                    + 0.10 * min(stress_mean / 2.0, 1.0)
                    + 0.10 * (1.0 - reliability),
                    0.0,
                    1.0,
                )
            )
            route_score = float(
                0.45 * min(planned_duration_h / 12.0, 1.0)
                + 0.40 * weather_risk_live
                + 0.15 * min(distance_km / 930.0, 1.0)
            )

            metric_a, metric_b, metric_c, metric_d = st.columns(4)
            metric_a.metric("Risk level", risk_prediction.risk_level)
            metric_b.metric("Risk score", f"{risk_prediction.risk_score:.3f}")
            metric_c.metric("Anomaly score", f"{anomaly_result['anomaly_score']:.3f}")
            metric_d.metric("Delay probability", f"{delay_prediction.delay_probability * 100:.1f}%")
            st.caption(f"{route_status} Suggested baseline: {auto_distance_km:.1f} km, {auto_duration_h:.2f} h.")

            left, right = st.columns(2)
            with left:
                st.markdown(render_risk_badge(risk_summary["risk_level"].upper()), unsafe_allow_html=True)
                st.write(risk_summary["summary_text"])
                st.write(risk_explanation["explanation_text"])
                st.write(f"Operational risk: {operational_risk:.3f}")
                st.write(f"Route score: {route_score:.3f} (lower is better)")
            with right:
                render_weather_widget(route_weather["origin"])
                render_weather_widget(route_weather["destination"])

            results_table = pd.DataFrame(
                {
                    "signal": [
                        "Anomaly flag",
                        "Anomaly reason",
                        "Delay estimate",
                        "Delay alert",
                        "Truck type",
                        "Temp controlled",
                    ],
                    "value": [
                        anomaly_result["anomaly_flag"],
                        anomaly_result["anomaly_reason"],
                        _format_delay(delay_prediction.delay_hours),
                        delay_prediction.metadata.get("alert", {}).get("message", "No alert"),
                        truck_type,
                        "Yes" if temp_controlled else "No",
                    ],
                }
            )
            st.dataframe(results_table, use_container_width=True)


def prepare_df() -> pd.DataFrame:
    df = load_operational_snapshot().copy()
    if "shipment_date" in df.columns:
        df["shipment_date"] = pd.to_datetime(df["shipment_date"], errors="coerce")
    if "weather_risk_live" not in df.columns:
        df["weather_risk_live"] = df["weather_risk"]
    if "month" not in df.columns:
        if "shipment_date" in df.columns and df["shipment_date"].notna().any():
            df["month"] = df["shipment_date"].dt.month.fillna(1).astype(int)
        else:
            df["month"] = 1
    if "pkg_enc" not in df.columns:
        df["pkg_enc"] = 0
    if "sample_enc" not in df.columns:
        df["sample_enc"] = 0
    return df


def apply_filters(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    st.sidebar.title("Cold-Chain AI")
    if "role" not in st.session_state:
        st.session_state["role"] = ROLE_OPTIONS[0]
    if "flagged_trucks" not in st.session_state:
        st.session_state["flagged_trucks"] = []

    role = st.sidebar.selectbox("View as", ROLE_OPTIONS, index=ROLE_OPTIONS.index(st.session_state["role"]))
    st.session_state["role"] = role

    if st.sidebar.button("🔄 Refresh Weather"):
        st.cache_data.clear()
        st.rerun()

    selected_levels = st.sidebar.multiselect(
        "Risk level",
        ["SAFE", "MODERATE", "HIGH", "CRITICAL"],
        default=["SAFE", "MODERATE", "HIGH", "CRITICAL"],
    )
    selected_routes = st.sidebar.multiselect(
        "Route",
        sorted(df["route_id"].astype(str).unique().tolist()),
        default=sorted(df["route_id"].astype(str).unique().tolist()),
    )

    filtered = df[df["risk_level"].isin(selected_levels) & df["route_id"].astype(str).isin(selected_routes)].copy()
    if "shipment_date" in filtered.columns and filtered["shipment_date"].notna().any():
        start = filtered["shipment_date"].dt.date.min()
        end = filtered["shipment_date"].dt.date.max()
        selection = st.sidebar.date_input("Date range", value=(start, end))
        if isinstance(selection, tuple) and len(selection) == 2:
            filtered = filtered[filtered["shipment_date"].dt.date.between(selection[0], selection[1])].copy()
    return role, filtered


def role_clinical(trucks: pd.DataFrame, risk_model: RiskPredictor) -> None:
    st.header("🏥 Clinical Coordinator")
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Shipments at spoilage risk", int((trucks["operational_risk"] >= 0.5).sum()))
    metric_b.metric("Mean viability score", f"{(trucks['viability_score'].clip(0, 1).mean() * 100):.1f}%")
    metric_c.metric("Active temperature excursions", int((trucks["anomaly_flag"] == 1).sum()))

    st.subheader("Medication Viability by Truck")
    columns = st.columns(2)
    for idx, (_, row) in enumerate(trucks.iterrows()):
        with columns[idx % 2]:
            viability = float(np.clip(row["viability_score"], 0.0, 1.0))
            viability_pct = int(round(viability * 100))
            bar_color = "#2A9D8F" if viability > 0.7 else "#E9C46A" if viability >= 0.4 else "#E63946"
            explanation = _explain_row(risk_model, row)
            st.markdown(f"### {row['truck_id']} | {row['origin']} → {row['destination']}")
            st.markdown(render_risk_badge(str(row["risk_level"])), unsafe_allow_html=True)
            st.caption(f"{row['truck_type']} | Temperature controlled: {'Yes' if int(row['temp_controlled']) == 1 else 'No'}")
            st.markdown(
                f"<div style='background:#E5E7EB;border-radius:999px;height:14px;'><div style='width:{viability_pct}%;background:{bar_color};height:14px;border-radius:999px;'></div></div>",
                unsafe_allow_html=True,
            )
            st.write(f"Viability: {viability_pct}%")
            st.markdown(
                f"- Weather: {row['weather_description']} (risk: {row['weather_risk_live'] * 100:.0f}%)\n"
                f"- Sensor: {row['anomaly_score']:.2f} — {'ALERT' if int(row['anomaly_flag']) == 1 else 'Normal'}\n"
                f"- Delay: {row['delay_h']:.1f}h estimated delay\n"
                f"- Truck: {row['truck_type']} ({'temp-controlled' if int(row['temp_controlled']) == 1 else 'non refrigerated'})"
            )
            if st.button("⚠️ Flag for review", key=f"flag-{row['truck_id']}") and row["truck_id"] not in st.session_state["flagged_trucks"]:
                st.session_state["flagged_trucks"].append(row["truck_id"])
                st.success(f"{row['truck_id']} flagged for review.")
            with st.expander(f"Detail for {row['truck_id']}"):
                timeline = _truck_timeline(row)
                fig = px.line(timeline, x="step", y="temperature_c", title="Temperature timeline")
                fig.add_hline(y=8.0, line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)
                st.metric("Anomaly score gauge", f"{row['anomaly_score']:.2f}")
                breakdown = pd.DataFrame(
                    {
                        "factor": ["Weather", "Delay", "Sensor", "Truck reliability gap"],
                        "impact": [
                            0.30 * row["weather_risk_live"],
                            0.25 * min(row["delay_h"] / 10.0, 1.0),
                            0.20 * row["anomaly_score"],
                            0.10 * (1.0 - row["airline_reliability"]),
                        ],
                    }
                )
                st.plotly_chart(
                    px.bar(
                        breakdown.sort_values("impact"),
                        x="impact",
                        y="factor",
                        orientation="h",
                        color="impact",
                        color_continuous_scale="YlOrRd",
                        title="Operational risk breakdown",
                    ),
                    use_container_width=True,
                )
                st.caption(explanation["explanation_text"])

    if st.session_state["flagged_trucks"]:
        st.subheader("Flagged trucks summary")
        st.write(", ".join(st.session_state["flagged_trucks"]))


def role_manager(trucks: pd.DataFrame) -> None:
    st.header("🚛 Supply Chain Manager")
    route_metrics = trucks.groupby("route_id", as_index=False).agg(
        mean_risk=("operational_risk", "mean"),
        mean_delay_h=("delay_h", "mean"),
        mean_route_score=("route_score", "mean"),
        truck_count=("truck_id", "count"),
    )
    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("On-time trucks", int((trucks["delay_h"] < 2).sum()))
    metric_b.metric("Delayed trucks", int((trucks["delay_h"] >= 6).sum()))
    metric_c.metric("Best performing route", route_metrics.loc[route_metrics["mean_risk"].idxmin(), "route_id"] if not route_metrics.empty else "N/A")
    metric_d.metric("Worst performing route", route_metrics.loc[route_metrics["mean_risk"].idxmax(), "route_id"] if not route_metrics.empty else "N/A")

    st.subheader("Delay Status by Truck")
    manager_table = trucks[
        [
            "truck_id",
            "truck_type",
            "temp_controlled",
            "route_id",
            "risk_level",
            "delay_h",
            "weather_description",
            "weather_risk_live",
            "operational_risk",
        ]
    ].sort_values("operational_risk", ascending=False)
    st.dataframe(manager_table.style.apply(_style_supply_chain, axis=1), use_container_width=True)

    st.subheader("Route Performance")
    if not route_metrics.empty:
        route_metrics["risk_bucket"] = pd.cut(
            route_metrics["mean_risk"],
            bins=[-0.001, 0.30, 0.50, 0.70, 1.0],
            labels=["SAFE", "MODERATE", "HIGH", "CRITICAL"],
            include_lowest=True,
        ).astype(str)
        st.plotly_chart(
            px.bar(
                route_metrics.sort_values("mean_delay_h", ascending=False),
                x="route_id",
                y="mean_delay_h",
                color="risk_bucket",
                title="Route Performance",
                color_discrete_map={"SAFE": "#2A9D8F", "MODERATE": "#E9C46A", "HIGH": "#F4A261", "CRITICAL": "#E63946"},
            ),
            use_container_width=True,
        )
        route_metrics["recommendation_score"] = 0.5 * route_metrics["mean_risk"] + 0.5 * (route_metrics["mean_delay_h"] / 10.0)
        best_route = route_metrics.sort_values("recommendation_score").iloc[0]
        best_truck = trucks[trucks["route_id"] == best_route["route_id"]].iloc[0]
        st.markdown(
            f"<div style='border:2px solid #2F80ED;border-radius:12px;padding:1rem;'>"
            f"<strong>Recommended route:</strong> {best_truck['origin']} → {best_truck['destination']} | "
            f"{best_truck['distance_km']:.0f} km by road | {best_truck['truck_type']} — "
            f"avg delay {best_route['mean_delay_h']:.1f}h, avg risk {best_route['mean_risk']:.2f}</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Truck Detail")
    selected_truck = st.selectbox("Pick truck_id", trucks["truck_id"].tolist())
    row = trucks[trucks["truck_id"] == selected_truck].iloc[0]
    journey_progress = float(np.clip(1.0 - (row["delay_h"] / max(row["planned_duration_h"], 1.0)), 0.0, 1.0)) * 100
    st.write(f"Current location estimate: {row['origin']} → {row['destination']}, {journey_progress:.0f}% through the journey.")
    st.caption(f"{row['truck_type']} | Temperature controlled: {'Yes' if int(row['temp_controlled']) == 1 else 'No'}")
    factor_frame = pd.DataFrame(
        {
            "factor": ["Live weather", "Delay", "Sensor anomaly", "Truck reliability gap"],
            "value": [
                row["weather_risk_live"],
                min(row["delay_h"] / 10.0, 1.0),
                row["anomaly_score"],
                1.0 - row["airline_reliability"],
            ],
        }
    )
    st.plotly_chart(px.bar(factor_frame, x="factor", y="value", color="value", color_continuous_scale="YlOrRd"), use_container_width=True)
    left_col, right_col = st.columns(2)
    with left_col:
        render_weather_widget(row["origin_weather"])
    with right_col:
        render_weather_widget(row["destination_weather"])
    if row["delay_h"] > 6:
        st.error(f"Estimated delay exceeds 6 hours ({row['delay_h']:.1f}h).")
    alternatives = route_metrics[~route_metrics["route_id"].eq(row["route_id"])].sort_values("mean_risk")
    alternative_route = alternatives.iloc[0]["route_id"] if not alternatives.empty else row["route_id"]
    st.info(
        f"Consider rerouting via {alternative_route.replace('-', ' → ')} — "
        f"weather risk on this truck route within France is "
        f"{'HIGH' if row['weather_risk_live'] >= 0.5 else 'MODERATE'} due to current conditions."
    )


def role_iot(trucks: pd.DataFrame) -> None:
    st.header("📡 Logistics & IoT Monitor")
    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Total trucks monitored", int(len(trucks)))
    metric_b.metric("Sensor alerts active", int((trucks["anomaly_flag"] == 1).sum()))
    metric_c.metric("Mean anomaly score", f"{trucks['anomaly_score'].mean():.2f}")
    metric_d.metric("Trucks with anomaly and high delay", int(((trucks["anomaly_flag"] == 1) & (trucks["delay_h"] > 6)).sum()))

    st.subheader("Fleet IoT Status")
    grid = st.columns(3)
    for idx, (_, row) in enumerate(trucks.iterrows()):
        border = "#E63946" if int(row["anomaly_flag"]) == 1 else "#E9C46A" if float(row["anomaly_score"]) >= 0.3 else "#2A9D8F"
        icon = "🔴" if int(row["anomaly_flag"]) == 1 else "🟡" if float(row["anomaly_score"]) >= 0.3 else "🟢"
        badge = "ALERT" if int(row["anomaly_flag"]) == 1 else "WARNING" if float(row["anomaly_score"]) >= 0.3 else "NORMAL"
        with grid[idx % 3]:
            st.markdown(
                f"<div style='border:2px solid {border};border-radius:12px;padding:1rem;margin-bottom:1rem;'>"
                f"<div style='font-weight:700'>{icon} {row['truck_id']}</div>"
                f"<div>Route: {row['origin']} → {row['destination']}</div>"
                f"<div>Truck: {row['truck_type']} | Temp controlled: {'Yes' if int(row['temp_controlled']) == 1 else 'No'}</div>"
                f"<div>Temp: {row['temperature_c']:.1f}°C | Rolling mean: {row['rolling_mean']:.1f}°C</div>"
                f"<div>Deviation: {row['deviation']:.2f} | Anomaly score: {row['anomaly_score']:.2f}</div>"
                f"<div>Status: <strong>{badge}</strong></div></div>",
                unsafe_allow_html=True,
            )

    st.subheader("Active Sensor Alerts")
    alerts = trucks[trucks["anomaly_flag"] == 1]
    if alerts.empty:
        st.success("No active sensor alerts.")
    else:
        for _, row in alerts.iterrows():
            st.error(
                f"🚨 ALERT — Truck {row['truck_id']} on {row['route_id']}\n\n"
                f"Temperature: {row['temperature_c']:.1f}°C | Deviation: {row['normalized_deviation']:.2f}σ\n\n"
                f"Anomaly score: {row['anomaly_score']:.2f}\n\n"
                f"Reason: {row['anomaly_reason']}\n\n"
                f"Weather context: {row['weather_description']}"
            )

    st.subheader("Truck Sensor Detail")
    selected_truck = st.selectbox("Pick truck_id for sensor detail", trucks["truck_id"].tolist(), key="iot-truck-detail")
    row = trucks[trucks["truck_id"] == selected_truck].iloc[0]
    timeline = _truck_timeline(row, points=18)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=timeline["step"], y=timeline["temperature_c"], mode="lines", name="Temperature"))
    fig.add_trace(go.Scatter(x=timeline["step"], y=timeline["rolling_mean"], mode="lines", name="Rolling mean"))
    fig.add_trace(go.Scatter(x=timeline["step"], y=timeline["upper"], mode="lines", line=dict(color="rgba(239,68,68,0.35)"), name="Mean + 2σ"))
    fig.add_trace(
        go.Scatter(
            x=timeline["step"],
            y=timeline["lower"],
            mode="lines",
            line=dict(color="rgba(239,68,68,0.35)"),
            fill="tonexty",
            fillcolor="rgba(239,68,68,0.08)",
            name="Mean - 2σ",
        )
    )
    fig.update_layout(title="Rolling temperature chart", xaxis_title="Reading window", yaxis_title="Temperature (°C)")
    st.plotly_chart(fig, use_container_width=True)

    hist = px.histogram(trucks, x="deviation", nbins=20, title="Deviation histogram")
    hist.add_vline(x=float(row["deviation"]), line_dash="dash", line_color="red")
    st.plotly_chart(hist, use_container_width=True)

    metrics = pd.DataFrame(
        {
            "metric": ["truck_type", "temp_controlled", "temperature_c", "rolling_mean", "rolling_std", "deviation", "normalized_deviation", "anomaly_score", "weather_description"],
            "value": [
                row["truck_type"],
                "Yes" if int(row["temp_controlled"]) == 1 else "No",
                row["temperature_c"],
                row["rolling_mean"],
                row["rolling_std"],
                row["deviation"],
                row["normalized_deviation"],
                row["anomaly_score"],
                row["weather_description"],
            ],
        }
    )
    st.dataframe(metrics, use_container_width=True)


def role_exec(trucks: pd.DataFrame) -> None:
    st.header("📊 Executive Overview")
    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Fleet risk score", f"{trucks['operational_risk'].mean() * 100:.1f}%")
    metric_b.metric("Medication at risk", int((trucks["operational_risk"] >= 0.5).sum()))
    metric_c.metric("Routes operating", int(trucks["route_id"].nunique()))
    metric_d.metric("Fleet anomaly rate", f"{trucks['anomaly_flag'].mean() * 100:.1f}%")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        by_route = trucks.groupby("route_id", as_index=False)["operational_risk"].mean()
        st.plotly_chart(
            px.bar(
                by_route.sort_values("operational_risk", ascending=False),
                x="route_id",
                y="operational_risk",
                color="operational_risk",
                title="Risk by Route",
                color_continuous_scale="YlOrRd",
            ),
            use_container_width=True,
        )
    with chart_right:
        st.plotly_chart(
            px.scatter(
                trucks,
                x="delay_h",
                y="operational_risk",
                color="risk_level",
                size="anomaly_score",
                title="Delay vs Risk — Fleet View",
                color_discrete_map={"SAFE": "#2A9D8F", "MODERATE": "#E9C46A", "HIGH": "#F4A261", "CRITICAL": "#E63946"},
            ),
            use_container_width=True,
        )

    st.subheader("Weather Impact")
    weather_table = trucks[["route_id", "origin_weather", "destination_weather", "weather_risk_live", "weather_description"]].copy()
    weather_table["origin_weather"] = weather_table["origin_weather"].apply(lambda item: f"{_weather_emoji(int(item.get('weather_code', 0)))} {item.get('city', '')}")
    weather_table["destination_weather"] = weather_table["destination_weather"].apply(lambda item: f"{_weather_emoji(int(item.get('weather_code', 0)))} {item.get('city', '')}")
    weather_table = weather_table.rename(columns={"weather_risk_live": "combined_weather_risk"})
    st.dataframe(
        weather_table.style.apply(
            lambda row: ["background-color:#FEF3C7;color:#92400E"] * len(row) if float(row["combined_weather_risk"]) > 0.5 else [""] * len(row),
            axis=1,
        ),
        use_container_width=True,
    )

    critical_count = int((trucks["risk_level"] == "CRITICAL").sum())
    anomaly_count = int((trucks["anomaly_flag"] == 1).sum())
    by_route = trucks.groupby("route_id", as_index=False)["operational_risk"].mean().sort_values("operational_risk", ascending=False)
    worst_route = by_route.iloc[0]["route_id"] if not by_route.empty else "N/A"
    worst_risk = float(by_route.iloc[0]["operational_risk"]) if not by_route.empty else 0.0
    weather_risk_count = int((weather_table["combined_weather_risk"] > 0.5).sum())
    flagged = ", ".join(st.session_state["flagged_trucks"]) if st.session_state["flagged_trucks"] else "none"

    st.subheader("Executive Summary")
    st.write(
        f"As of today, {critical_count} shipments are at critical risk and {anomaly_count} trucks have active sensor alerts "
        f"across truck routes within France. The highest-risk route is {worst_route} with mean risk score {worst_risk:.0%}. "
        f"Real-time weather data shows {weather_risk_count} routes currently affected by adverse conditions. "
        f"Immediate review recommended for: {flagged}."
    )


def main() -> None:
    role, filtered = apply_filters(prepare_df())
    st.title("Cold-Chain AI")
    st.caption("France-only clinical trial cold-chain monitoring with truck-level road logistics and live weather integration.")
    if filtered.empty:
        st.warning("No shipments match the selected filters.")
        return
    extra_columns = [
        "truck_id",
        "route_id",
        "operational_risk",
        "weather_description",
        "weather_risk_live",
        "rolling_mean",
        "rolling_std",
        "deviation",
        "normalized_deviation",
        "airline_reliability",
        "route_score",
        "origin_weather",
        "destination_weather",
        "month",
        "pkg_enc",
        "sample_enc",
        "fa6_mean",
        "fa6_max",
        "stress_mean",
        "stress_max",
        "accel_mean",
        "accel_max",
        "bag_id",
    ]
    available_extra_columns = [column for column in extra_columns if column in filtered.columns]
    trucks = get_truck_view(filtered).merge(
        filtered[available_extra_columns].drop_duplicates(subset=["truck_id"]),
        on="truck_id",
        how="left",
    )
    risk_model = get_risk_model()
    render_scenario_sandbox(filtered, risk_model)

    if role == "🏥 Clinical Coordinator":
        role_clinical(trucks, risk_model)
    elif role == "🚛 Supply Chain Manager":
        role_manager(trucks)
    elif role == "📡 Logistics & IoT Monitor":
        role_iot(trucks)
    elif role == "📊 Executive Overview":
        role_exec(trucks)


if __name__ == "__main__":
    main()
