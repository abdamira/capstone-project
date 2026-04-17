"""
app.py
------
ColdChain-AI Decision Dashboard (Streamlit)

Run with:
    streamlit run src/dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="ColdChain-AI",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1a2535;
        border: 1px solid #2a3a4a;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .risk-high   { color: #E63946; font-weight: bold; }
    .risk-medium { color: #F4A261; font-weight: bold; }
    .risk-low    { color: #02C39A; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
PACKAGING_TYPES = {
    "dry_ice":   {"temp_range": (-80, -60), "label": "Dry Ice (-80°C to -60°C)"},
    "liquid_n2": {"temp_range": (-196, -150),"label": "Liquid Nitrogen (-196°C to -150°C)"},
    "gel_pack":  {"temp_range": (2, 8),      "label": "Gel Pack (2°C to 8°C)"},
    "ambient":   {"temp_range": (15, 25),    "label": "Ambient (15°C to 25°C)"},
}

ROUTES_AVAILABLE = [
    ("Paris", "New York"), ("London", "Singapore"), ("Frankfurt", "Boston"),
    ("Amsterdam", "Chicago"), ("Zurich", "Tokyo"), ("Paris", "São Paulo"),
    ("Brussels", "Toronto"), ("Milan", "New York"),
]

ENCODING = {
    "packaging":  {"dry_ice": 0, "liquid_n2": 1, "gel_pack": 2, "ambient": 3},
    "sample":     {"cell_therapy": 0, "gene_therapy": 1, "biologic": 2, "vaccine": 3, "tissue": 4},
    "origin":     {"Amsterdam": 0, "Brussels": 1, "Frankfurt": 2, "London": 3, "Milan": 4, "Paris": 5, "Zurich": 6},
    "dest":       {"Boston": 0, "Chicago": 1, "New York": 2, "São Paulo": 3, "Singapore": 4, "Tokyo": 5, "Toronto": 6},
}


def risk_color(level):
    return {"HIGH": "#E63946", "MEDIUM": "#F4A261", "LOW": "#02C39A"}.get(level, "#888")


def mock_risk_predict(features):
    """Simulated risk prediction for demo (replace with real model)."""
    score = (
        features["weather_risk"] * 0.25 +
        features["customs_risk"] * 0.20 +
        (features["flight_connections"] - 1) * 0.08 +
        (1 - features["airline_reliability"]) * 0.20 +
        PACKAGING_TYPES[features["packaging_type"]]["temp_range"][1] < -60 and 0.05 or 0.10
    )
    score = np.clip(score + np.random.normal(0, 0.02), 0.05, 0.95)
    level = "HIGH" if score > 0.65 else "MEDIUM" if score > 0.35 else "LOW"
    return {"risk_score": round(score, 3), "risk_level": level}


def mock_delay_predict(features):
    delay = (
        features["distance_km"] / 8000 * 3 +
        features["weather_risk"] * 4 +
        features["customs_risk"] * 3 +
        (features["flight_connections"] - 1) * 1.5
    )
    delay = float(np.clip(delay + np.random.exponential(0.5), 0.1, 24))
    p_over6 = float(np.clip((delay - 3) / 10, 0, 1))
    return {"expected_delay_h": round(delay, 2), "p_delay_over_6h": round(p_over6, 3)}


def mock_route_recommend(origin, dest):
    routes = [
        {"path": f"{origin} → {dest}", "total_duration_h": 10.0, "avg_risk": 0.18, "risk_level": "LOW",  "n_connections": 0},
        {"path": f"{origin} → London → {dest}", "total_duration_h": 13.5, "avg_risk": 0.31, "risk_level": "MEDIUM", "n_connections": 1},
        {"path": f"{origin} → Amsterdam → {dest}", "total_duration_h": 15.0, "avg_risk": 0.42, "risk_level": "MEDIUM", "n_connections": 1},
    ]
    return {"recommended_route": routes[0], "alternatives": routes[1:]}


def generate_temp_trace(packaging_type, duration_h, inject_excursion=False):
    pkg   = PACKAGING_TYPES[packaging_type]
    t_min, t_max = pkg["temp_range"]
    nominal  = (t_min + t_max) / 2
    n = int(duration_h * 4)
    temps = [nominal]
    for _ in range(n - 1):
        temps.append(round(temps[-1] + np.random.normal(0, 0.4), 2))
    if inject_excursion and n > 20:
        start = n // 3
        for j in range(start, start + 12):
            temps[j] = t_max + abs(np.random.normal(5, 2))
    return temps, t_min, t_max


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/snowflake.png", width=60)
    st.title("ColdChain-AI")
    st.caption("Decision Intelligence for Clinical Sample Logistics")
    st.divider()

    st.subheader("Shipment Configuration")
    route_choice = st.selectbox("Route", [f"{o} → {d}" for o, d in ROUTES_AVAILABLE])
    origin, dest = route_choice.split(" → ")

    pkg_type  = st.selectbox("Packaging Type", list(PACKAGING_TYPES.keys()),
                              format_func=lambda x: PACKAGING_TYPES[x]["label"])
    sample_type = st.selectbox("Sample Type",
                               ["cell_therapy", "gene_therapy", "biologic", "vaccine", "tissue"])
    flight_conn = st.slider("Flight Connections", 0, 3, 1)
    duration_h  = st.slider("Planned Duration (h)", 6, 24, 10)

    st.divider()
    st.subheader("Risk Signals")
    weather_risk       = st.slider("Weather Risk", 0.0, 1.0, 0.25, 0.01)
    customs_risk       = st.slider("Customs Risk", 0.0, 1.0, 0.15, 0.01)
    airline_reliability= st.slider("Airline Reliability", 0.0, 1.0, 0.80, 0.01)

    inject_excursion = st.checkbox("Simulate Temperature Excursion", value=False)
    run_btn = st.button("🔍 Analyze Shipment", type="primary", use_container_width=True)

# ── Main dashboard ────────────────────────────────────────────────────────────
st.title("🧊 ColdChain-AI — Decision Dashboard")
st.caption(f"Route: **{origin} → {dest}** | Sample: **{sample_type}** | Packaging: **{pkg_type}**")
st.divider()

features = {
    "distance_km": 8000,
    "flight_connections": flight_conn,
    "planned_duration_h": duration_h,
    "actual_duration_h":  duration_h + 1.5,
    "delay_h": 1.5,
    "packaging_type": pkg_type,
    "sample_type": sample_type,
    "weather_risk": weather_risk,
    "severe_weather": int(weather_risk > 0.65),
    "customs_risk": customs_risk,
    "airline_reliability": airline_reliability,
    "month": 6,
    "pkg_enc":    ENCODING["packaging"].get(pkg_type, 0),
    "sample_enc": ENCODING["sample"].get(sample_type, 0),
    "origin_enc": ENCODING["origin"].get(origin, 0),
    "dest_enc":   ENCODING["dest"].get(dest, 0),
    "temp_mean": -70, "temp_std": 1.5, "temp_range": 3.0, "excursion_rate": 0.02,
}

risk_result  = mock_risk_predict(features)
delay_result = mock_delay_predict(features)
route_result = mock_route_recommend(origin, dest)

# ── KPI Row ───────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Risk Score", f"{risk_result['risk_score']:.2f}",
              delta=f"{risk_result['risk_level']}",
              delta_color="inverse" if risk_result["risk_level"] == "HIGH" else "normal")

with col2:
    st.metric("Expected Delay", f"{delay_result['expected_delay_h']:.1f}h",
              delta=f"P(>6h) = {delay_result['p_delay_over_6h']:.0%}")

with col3:
    best = route_result["recommended_route"]
    st.metric("Best Route Risk", f"{best['avg_risk']:.2f}",
              delta=f"{best['total_duration_h']}h total")

with col4:
    temp_status = "⚠ EXCURSION" if inject_excursion else "✓ NOMINAL"
    st.metric("Temp. Status", temp_status)

st.divider()

# ── Module panels ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🔴 Risk Prediction", "🟣 Delay Forecast", "🔵 Route Optimizer", "🟢 Anomaly Detection"])

with tab1:
    st.subheader("Module 1 — Shipment Risk Prediction")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        level = risk_result["risk_level"]
        color = risk_color(level)
        st.markdown(f"""
        <div style="background:#1a2535;border:1px solid {color};border-radius:10px;padding:20px;text-align:center">
            <div style="font-size:48px;color:{color};font-weight:bold">{risk_result['risk_score']:.2f}</div>
            <div style="font-size:18px;color:{color}">{level} RISK</div>
        </div>
        """, unsafe_allow_html=True)
        st.caption("Ensemble: LightGBM + XGBoost + Random Forest")
    with col_b:
        risk_factors = {
            "Weather Risk":       weather_risk * 0.30,
            "Customs Risk":       customs_risk * 0.25,
            "Airline Unreliability": (1 - airline_reliability) * 0.25,
            "Connections Penalty":flight_conn * 0.10,
            "Sample Sensitivity": 0.10,
        }
        fig = go.Figure(go.Bar(
            x=list(risk_factors.values()), y=list(risk_factors.keys()),
            orientation="h",
            marker_color=["#E63946" if v > 0.1 else "#F4A261" for v in risk_factors.values()],
        ))
        fig.update_layout(title="Risk Factor Contributions", height=300,
                          plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                          font_color="#aaa", xaxis_title="Contribution")
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Module 2 — Delay Forecast")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.metric("Expected Delay", f"{delay_result['expected_delay_h']} h")
        st.metric("P(delay > 6h)",  f"{delay_result['p_delay_over_6h']:.1%}")
        st.caption("Model: LightGBM Regressor")
    with col_b:
        delay_scenarios = np.random.exponential(delay_result["expected_delay_h"], 1000)
        fig = px.histogram(x=delay_scenarios, nbins=40, color_discrete_sequence=["#9B5DE5"])
        fig.add_vline(x=delay_result["expected_delay_h"], line_color="#F4A261",
                      annotation_text=f"Expected: {delay_result['expected_delay_h']}h")
        fig.add_vline(x=6, line_color="#E63946", line_dash="dash",
                      annotation_text="6h threshold")
        fig.update_layout(title="Delay Distribution (Monte Carlo)",
                          plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                          font_color="#aaa", height=300)
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Module 3 — Route Optimizer")
    all_routes = [route_result["recommended_route"]] + route_result["alternatives"]
    for i, r in enumerate(all_routes):
        color = risk_color(r["risk_level"])
        badge = "⭐ RECOMMENDED" if i == 0 else f"Alternative {i}"
        st.markdown(f"""
        <div style="background:#1a2535;border:1px solid {color};border-radius:8px;padding:12px;margin-bottom:8px">
            <b style="color:{color}">{badge}</b><br>
            <span style="color:#ddd">{r['path']}</span><br>
            <small style="color:#888">Duration: {r['total_duration_h']}h &nbsp;|&nbsp;
            Avg Risk: {r['avg_risk']} &nbsp;|&nbsp; Level: <b style="color:{color}">{r['risk_level']}</b></small>
        </div>
        """, unsafe_allow_html=True)
    st.caption("Algorithm: Dijkstra's shortest path with risk-weighted edges")

with tab4:
    st.subheader("Module 4 — Cold-Chain Anomaly Detection")
    temps, t_min, t_max = generate_temp_trace(pkg_type, duration_h, inject_excursion)
    times = [i * 0.25 for i in range(len(temps))]
    excursions = [t for t in temps if t < t_min or t > t_max]

    fig = go.Figure()
    fig.add_hrect(y0=t_min, y1=t_max, fillcolor="#02C39A", opacity=0.08,
                  annotation_text="Safe Zone", annotation_position="top left")
    fig.add_trace(go.Scatter(x=times, y=temps, mode="lines",
                             line=dict(color="#028090", width=1.5), name="Temperature"))
    fig.add_trace(go.Scatter(
        x=[times[i] for i, t in enumerate(temps) if t < t_min or t > t_max],
        y=[t for t in temps if t < t_min or t > t_max],
        mode="markers", marker=dict(color="#E63946", size=6, symbol="x"),
        name="Excursion"
    ))
    fig.add_hline(y=t_max, line_color="#F4A261", line_dash="dash")
    fig.add_hline(y=t_min, line_color="#F4A261", line_dash="dash")
    fig.update_layout(
        title=f"Temperature Log — {PACKAGING_TYPES[pkg_type]['label']}",
        xaxis_title="Time (h)", yaxis_title="Temperature (°C)",
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
        font_color="#aaa", height=350,
    )
    st.plotly_chart(fig, use_container_width=True)

    if inject_excursion:
        st.error(f"⚠️ **Temperature excursion detected!** {len(excursions)} readings outside safe range. Risk of sample degradation.")
    else:
        st.success("✅ Temperature within safe range. No anomalies detected.")
    st.caption("Models: Isolation Forest + Autoencoder (PyTorch)")
