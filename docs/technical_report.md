# Cold-Chain AI Technical Report

## 1. Project Overview

### 1.1 Project title

AI-Driven Decision Intelligence Platform for Cold-Chain Clinical Trial Logistics

### 1.2 Problem statement

Clinical trial samples and temperature-sensitive pharmaceutical materials must be transported under strict thermal constraints. A failure in temperature control, route planning, or shipment timing can compromise:

- sample integrity
- trial reliability
- patient safety
- regulatory compliance

The project addresses this problem by building a modular cold-chain intelligence platform that combines monitoring, prediction, anomaly detection, and route decision support into one operational system.

### 1.3 Main objective

The goal is to provide actionable intelligence for logistics teams by answering four operational questions:

1. Is this shipment at risk of cold-chain failure?
2. Are the IoT sensor patterns abnormal?
3. Is the shipment likely to be delayed?
4. What is the best route under current operational constraints?

### 1.4 Platform capabilities

The platform is organized into four AI modules:

- `Risk Predictor`
  Predicts cold-chain failure or spoilage risk.
- `Anomaly Detector`
  Detects abnormal IoT sensor behavior.
- `Delay Estimator`
  Predicts shipment delay duration and critical-delay probability.
- `Routing Optimization Engine`
  Recommends truck routes that balance time, weather exposure, and operational risk.

### 1.5 End users

The system is designed for multiple operational roles:

- clinical coordinator
- supply chain manager
- logistics and IoT monitor
- executive / management reporting

## 2. Business Context

The platform is designed as an internal operational layer for a pharmaceutical company managing clinical trial sample transportation.

In the final product vision:

- each shipment is assigned to a dedicated truck
- each truck is instrumented with IoT temperature monitoring
- only active truck routes appear in the dashboard
- each active shipment receives:
  - risk scoring
  - anomaly status
  - delay outlook
  - route context
  - weather context

This creates a live decision-support environment rather than a static reporting tool.

## 3. System Architecture

### 3.1 Architectural principle

The system is modular by design. Each AI module can be trained and evaluated independently, but all modules feed a shared operational layer and dashboard.

### 3.2 High-level pipeline

```text
France truck route network
  + medication definitions
  + truck capabilities
  + seasonal weather profiles
  + IoT temperature simulation
    ->
Synthetic shipment generation
    ->
Processed feature datasets
    ->
Independent AI modules
    ->
Unified operational snapshot
    ->
Role-based Streamlit dashboard
```

### 3.3 Main repository areas

- [`src/cold_chain_ai/data`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\data)
  data loading, synthetic generation, unified pipeline, weather integration
- [`src/cold_chain_ai/models`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\models)
  all four model modules
- [`src/cold_chain_ai/api`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\api)
  Streamlit dashboard
- [`src/cold_chain_ai/evaluation`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\evaluation)
  evaluation and reporting utilities
- [`data/processed`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\data\processed)
  generated module-ready CSV datasets
- [`docs`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\docs)
  architecture, presentation notes, figures, and reports

## 4. Data Strategy

### 4.1 Why a synthetic operational dataset was needed

No public dataset fully covers the end-to-end pharmaceutical cold-chain process. For this reason, the platform originally combined subsystem datasets and later evolved toward a domain-specific synthetic generator.

The final direction of the project is:

- France only
- truck only
- domestic road transport only
- realistic inter-city routing

This avoids logically incorrect routes such as truck shipments from Paris to New York.

### 4.2 France-only dataset design

The current synthetic data generator is implemented in:

- [`synthetic_shipments.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\data\synthetic_shipments.py)

It models:

- 12 major French cities
- real or verified road distances between city pairs
- temperature-sensitive medication types
- refrigerated and non-refrigerated truck types
- seasonal French weather patterns
- shipment delays and thermal drift

### 4.3 French city network

The France routing network contains the following cities:

- Paris
- Lyon
- Marseille
- Toulouse
- Bordeaux
- Nantes
- Strasbourg
- Lille
- Nice
- Rennes
- Montpellier
- Clermont

Each city includes metadata:

- latitude / longitude
- region
- site type
- traffic factor

### 4.4 Road network logic

The generator uses a road-distance dictionary for realistic domestic truck routes.

For each city pair:

- if a verified road distance exists, it is used directly
- otherwise, distance is approximated by:

```text
road_distance ≈ haversine_distance × 1.3
```

Only routes with:

```text
road_distance <= 850 km
```

are kept in the operational route network.

This creates a France-only truck route space consistent with same-day or regulated road transport operations.

### 4.5 Medication types

The synthetic generator includes six medication / sample profiles:

- Biological sample
- Vaccine
- Blood plasma
- Tissue sample
- Reagent kit
- Cell therapy

Each profile defines:

- optimal storage temperature
- maximum allowed variation
- criticality level
- short code

### 4.6 Truck types

The platform models four transport vehicle categories:

- Refrigerated Van
- Isothermal Truck
- Cryogenic Carrier
- Standard Courier

Each truck profile defines:

- temperature-control capability
- payload capacity
- reliability
- label

Business rule:

If medication criticality is `critical` and the selected truck is not temperature-controlled, the shipment is reassigned to a refrigerated truck.

### 4.7 Seasonal weather profiles

The generator models month-level French weather conditions with:

- average external temperature
- baseline weather risk
- seasonal description

This allows the dataset to represent:

- winter snow / frost risk
- summer heat risk
- autumn rain / fog exposure

## 5. Synthetic Shipment Generation Logic

### 5.1 Generation workflow

For each shipment:

1. A valid French route is selected.
2. A medication type is selected.
3. A truck type is selected.
4. Shipment date and month are generated.
5. Seasonal weather risk is computed.
6. Delay duration is simulated.
7. IoT temperature readings are generated.
8. Anomaly features are computed.
9. Risk score is computed.
10. Route score and delay probability are computed.
11. Rows are written to all module-specific datasets and the unified shipment dataset.

### 5.2 Shipment identifiers

The France generator uses fixed identifier formats:

- `shipment_id = FR-SHP-{i:05d}`
- `truck_id = FR-TRUCK-{1000+i:04d}`

### 5.3 Weather risk formula

Weather risk is computed from:

- seasonal base risk
- mountain-route bonus
- summer heat bonus
- route length bonus

Formula:

```text
weather_risk =
min(base_risk + mountain_bonus + heat_bonus + distance_bonus, 1.0)
```

This reflects the fact that longer routes and mountain crossings increase exposure, while summer introduces thermal stress for refrigerated transport.

### 5.4 Delay simulation

Planned route duration is derived from distance and road speed assumptions:

```text
base_speed = 75 km/h if distance > 200 else 60 km/h
planned_h = distance_km / base_speed
```

The final delay includes:

- traffic delay
- weather delay
- incident delay
- mandatory rest stop on long routes

Formula:

```text
actual_h = planned_h + traffic_delay_h + weather_delay_h + incident_delay_h + rest_h
delay_h = traffic_delay_h + weather_delay_h + incident_delay_h
```

### 5.5 IoT reading simulation

Temperature readings are generated with:

- drift toward the medication’s optimal temperature
- Gaussian sensor noise
- weather-related excursion shocks
- refrigeration failure shocks for low-reliability trucks

This creates a realistic temperature trace rather than static values.

### 5.6 Anomaly feature calculation

From the generated readings, the system computes:

- mean temperature
- rolling mean
- rolling standard deviation
- average deviation from target
- normalized deviation
- maximum z-score
- threshold breach count
- anomaly score
- anomaly flag
- anomaly reason

The anomaly score formula is:

```text
anomaly_score =
min(0.65 * min(normalized_deviation, 1.0)
  + 0.35 * min(std_temp / 2.0, 1.0), 1.0)
```

The anomaly flag is raised if either:

- `max_z > 2.5`
- at least 3 threshold breaches occur

### 5.7 Risk score calculation

The shipment risk score combines:

- weather risk
- delay exposure
- anomaly score
- truck reliability gap
- medication criticality

Base formula:

```text
base_risk =
0.30 * weather_risk
+ 0.25 * min(delay_h / 8.0, 1.0)
+ 0.20 * anomaly_score
+ 0.15 * (1.0 - truck_reliability)
+ 0.10 * min(delay_h / 10.0, 1.0)
```

Then criticality weighting is applied:

```text
risk_score = min(base_risk * criticality_weight, 1.0)
```

with:

- `critical -> 1.3`
- `high -> 1.1`
- `medium -> 0.9`

### 5.8 Delay probability

The delay probability is an operational score for late-shipment escalation:

```text
delay_probability =
min(0.40 * min(delay_h / 8, 1)
  + 0.35 * weather_risk
  + 0.25 * (1 - truck_reliability), 1.0)
```

### 5.9 Route scoring

Two route-related scores are generated:

`edge_risk_weight`

```text
0.45 * normalized_time
+ 0.40 * weather_risk
+ 0.15 * (1 - truck_reliability)
```

`route_score`

```text
0.45 * normalized_time
+ 0.40 * weather_risk
+ 0.15 * normalized_distance
```

These scores are later consumed by the routing module and the dashboard.

## 6. Generated Datasets

The France generator produces five CSV files in `data/processed/`.

### 6.1 `features_routing.csv`

Used by the routing optimization module.

Contains:

- route identifiers
- city metadata
- distance and duration
- weather risk
- truck compatibility metadata
- route score
- edge risk score
- compatibility columns preserved for the existing model

### 6.2 `features_delay.csv`

Used by the delay estimator.

Contains:

- route and duration fields
- distance-derived features
- route complexity
- reliability gap
- month cyclic encoding
- delay target variables
- critical-delay label

### 6.3 `features_risk.csv`

Used by the risk predictor.

Contains:

- shipment and route context
- thermal statistics
- weather and delay context
- medication characteristics
- anomaly score
- spoilage flag

### 6.4 `features_anomaly.csv`

Used by the anomaly detector.

Contains:

- temperature summary statistics
- normalized deviation
- threshold breach count
- anomaly score
- anomaly flag
- anomaly reason

### 6.5 `unified_shipments.csv`

Used by the dashboard and unified operational layer.

Contains:

- one row per shipment / truck
- operational route context
- thermal state
- delay state
- risk state
- anomaly state
- route scoring context

## 7. Unified Data Pipeline

### 7.1 Purpose

The unified pipeline provides a single operational snapshot for the dashboard and services.

It is implemented in:

- [`unified_pipeline.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\data\unified_pipeline.py)

### 7.2 Public API

The unified pipeline exposes:

- `build_unified_shipment_dataset()`
- `get_operational_snapshot()`
- `enrich_with_live_weather()`
- `get_truck_view()`

### 7.3 Schema normalization

Because the project evolved from older prototype datasets, the unified pipeline includes compatibility logic to map legacy fields such as:

- `eta_delay_h -> delay_h`
- `carrier_reliability -> airline_reliability`
- `cargo_temperature_c -> temperature_c`

This keeps the dashboard resilient while the processed France dataset is being regenerated.

### 7.4 Weather integration

The unified pipeline enriches each route with live weather from:

- [`weather_api.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\data\weather_api.py)

This component uses the Open-Meteo API to fetch:

- current temperature
- humidity
- wind speed
- precipitation
- WMO weather code
- route-level weather risk

### 7.5 Operational risk score

The unified dashboard risk is computed as:

```text
operational_risk =
0.30 * weather_risk_live
+ 0.25 * min(delay_h / 10, 1)
+ 0.20 * anomaly_score
+ 0.15 * customs_risk
+ 0.10 * (1 - airline_reliability)
```

In the France-only model:

- `customs_risk = 0`
- `flight_connections = 0`

These compatibility fields remain in the data only so the existing model interfaces do not break.

### 7.6 Risk levels

Operational thresholding is:

- `>= 0.70 -> CRITICAL`
- `>= 0.50 -> HIGH`
- `>= 0.30 -> MODERATE`
- otherwise `SAFE`

## 8. AI Modules

## 8.1 Risk Predictor

The Risk Predictor is the strongest predictive module in the platform and the most directly tied to shipment viability. Its objective is to estimate whether a shipment is likely to drift into spoilage conditions and to convert that estimate into an operational risk level that can be acted on by logistics or clinical teams.

Implementation file:

- [`risk_predictor/model.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\models\risk_predictor\model.py)

The model uses a soft-voting ensemble classifier built from Random Forest, Gradient Boosting, and XGBoost when available, with Logistic Regression retained as a fallback. This design was chosen because the problem is multiclass, tabular, and nonlinear: spoilage risk depends on interactions between journey duration, delay accumulation, weather exposure, transport reliability, and thermal instability.

Key model inputs include:

- route distance
- planned versus actual duration
- delay hours
- weather risk and customs risk
- airline or carrier reliability
- temperature summary statistics
- excursion rate
- encoded shipment and route context fields

The model outputs:

- `risk_score` as a continuous severity score
- `risk_level` as one of `SAFE`, `MODERATE`, `HIGH`, or `CRITICAL`

Operational thresholds are:

- `CRITICAL >= 0.70`
- `HIGH >= 0.50`
- `MODERATE >= 0.30`
- `SAFE < 0.30`

Final validated performance on the current balanced training set:

| Metric | Value |
|---|---:|
| Macro AUC (OvR) | 0.961 |
| F1-macro | 0.775 |
| Accuracy | 0.815 |
| Recall on HIGH+CRITICAL | 0.950 |
| AUC SAFE | 0.983 |
| AUC MODERATE | 0.937 |
| AUC HIGH | 0.946 |
| AUC CRITICAL | 0.979 |

Interpretation:

- An AUC of `0.961` means the model ranks a genuinely risky shipment above a safer shipment about 96.1% of the time.
- The high recall on the `HIGH` and `CRITICAL` classes is especially important operationally, because missing a dangerous shipment is more costly than over-monitoring a moderate one.

The module also includes SHAP explainability, allowing the dashboard to show why a shipment was flagged. This is particularly important in clinical logistics, where decisions must be traceable and defensible to quality officers and auditors.

## 8.2 Anomaly Detector

The Anomaly Detector monitors sensor behaviour at the shipment-window level and is designed to surface unusual IoT patterns before they propagate into full cold-chain failure. After several iterations, the final version was reverted to a clean Isolation Forest architecture. This choice is both technically and operationally justified: anomaly events are structurally rare, labels are often incomplete, and unsupervised anomaly scoring avoids overfitting to potentially fragile label definitions.

Implementation file:

- [`anomaly_detector/model.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\models\anomaly_detector\model.py)

Core inputs include:

- temperature and dispersion features (`temperature_c`, `rolling_std`, `normalized_deviation`, `max_z_score`)
- threshold breach counts
- real healthcare IoT features (`fa6_mean`, `fa6_max`, `stress_mean`, `stress_max`, `accel_mean`, `accel_max`, `hum_mean`, `door_events`, `hi_drop_rate`)
- temporal pattern features (`temp_slope`, `mean_shift`, `cumulative_drift`, `spike_rate`, `late_deviation`)

The model outputs:

- `anomaly_flag`
- `anomaly_score`
- `anomaly_reason`
- `refrigeration_stability_score = 1 - anomaly_score`

Final evaluated performance on the real healthcare IoT dataset:

| Metric | Value |
|---|---:|
| Precision | 0.588 |
| Recall | 0.586 |
| F1-score | 0.587 |
| AUC-ROC | 0.745 |
| Predicted anomaly rate | 37.8% |
| True anomaly rate | 38.0% |

Interpretation:

- The anomaly rate predicted by the model is almost perfectly aligned with the true labelled rate, which indicates that the contamination parameter is well calibrated.
- An AUC of `0.745` shows that the unsupervised anomaly score meaningfully separates abnormal and normal windows, even though the model has no access to labels during training.
- The resulting detector is a defensible operational baseline: it is less fragile than the earlier overfit supervised variants and better aligned with how anomaly detection is normally deployed in regulated monitoring environments.

For dashboard explainability, the model still returns a human-readable `anomaly_reason`, for example a temperature excursion, a handling stress event, a vibration shock, or a generic multivariate anomaly description when no single threshold dominates.

## 8.3 Delay Estimator

The Delay Estimator predicts both shipment delay duration and the probability that a shipment will exceed a critical delay threshold of six hours. This module uses a two-head design because the business problem has two distinct outputs: operators need both a numeric time estimate and a binary escalation signal.

Implementation file:

- [`delay_estimator/model.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\models\delay_estimator\model.py)

Architecture:

- regression head for continuous `delay_minutes`
- classification head for binary `delay_over_6h`

The regression head trains on `log1p(delay_minutes)` and then applies the inverse transform during prediction. This was introduced because delay values are strongly right-skewed: most shipments have limited delays, while a smaller number have very large delays. The classification head is used for operational escalation and is more useful in practice than relying on the regressor alone.

The model outputs:

- `delay_minutes`
- `delay_hours`
- `delay_probability`
- `delay_prediction`

Final validated results:

| Metric | Value |
|---|---:|
| Classification precision | 0.243 |
| Classification recall | 0.813 |
| Classification F1 | 0.375 |
| Classification accuracy | 0.458 |
| MAE (hours) | 2.087 |
| R² on log target | 0.151 |
| R² on original scale | -0.138 |

Interpretation:

- The classification head is the more useful of the two: it catches about 81.3% of critical delays, which is operationally valuable for alerting.
- The regression head remains weak on exact delay magnitude. The negative R² on the original scale means its numeric forecasts should be treated as indicative rather than precise.
- This is consistent with the nature of delay processes, which are influenced by unobserved incidents such as traffic, loading delays, and route disruptions.

The delay alert thresholds used by the dashboard are:

- `Critical`: `delay_h > 6` or `delay_probability > 0.50`
- `Warning`: `2 <= delay_h <= 6` or `0.25 <= delay_probability <= 0.50`
- `On Track`: below those thresholds

## 8.4 Routing Optimization Engine

The Routing Optimization Engine recommends the best domestic truck route under the France-only logistics model. Unlike the predictive modules, this component is not a classifier; it is a multi-objective scoring engine designed to rank candidate routes transparently.

Implementation file:

- [`routing_optimization/model.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\models\routing_optimization\model.py)

Objective:

- minimize travel time
- minimize route exposure to risk
- penalize structurally more difficult routes

The default scoring logic is:

```text
composite_score = 0.45 * time_norm
                + 0.40 * weather_risk
                + 0.15 * distance_norm
```

Interpretation:

- lower score = better route

In the France-only dataset, flight connections and customs risk are no longer meaningful. The dominant route differentiators are therefore:

- road distance
- planned travel duration
- live weather exposure
- truck reliability and route edge risk

Current evaluation summary:

| Metric | Value |
|---|---:|
| Routes evaluated | 2000 |
| Average composite score | 0.413 |

The Routing Engine is especially useful in the dashboard because coordinators can change the relative weighting of time, risk, and distance and immediately see how route rankings change. This makes the optimisation process transparent and operationally adjustable rather than fixed as a black-box output.

## 9. Dashboard Design

### 9.1 Frontend

The dashboard is implemented in:

- [`dashboard_app.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\api\dashboard_app.py)

using:

- Streamlit
- Plotly

### 9.2 Role-based design

The dashboard supports four views:

- Clinical Coordinator
- Supply Chain Manager
- Logistics & IoT Monitor
- Executive Overview

### 9.3 Truck-level focus

The current dashboard is built around:

- one truck per shipment
- France-only domestic routes
- truck type and temperature-control status
- live route weather

### 9.4 Operational logic

The dashboard now emphasizes:

- truck type
- temperature-controlled status
- route weather
- delay
- anomaly score
- operational risk

instead of airline or customs logic.

## 10. Explainability and Decision Support

The project includes two levels of explainability:

1. model-level explainability
   via SHAP in the risk module
2. operational explainability
   via deterministic rule-based anomaly alerts and interpretable dashboard formulas

This is important because logistics teams need to know not only that a shipment is risky, but also why.

## 11. Evaluation Strategy

### 11.1 General approach

Each module is evaluated separately according to its task type.

### 11.2 Risk predictor metrics

- AUC
- precision
- recall
- F1-score
- ROC curve
- confusion matrix
- SHAP feature importance

### 11.3 Anomaly detector metrics

- precision
- recall
- F1-score
- confusion matrix

### 11.4 Delay estimator metrics

Regression head:

- MAE in hours
- R² on log scale
- R² on original scale

Classification head:

- accuracy
- precision
- recall
- F1-score
- AUC
- confusion matrix

### 11.5 Routing engine metrics

- mean route score
- route risk distribution
- comparison of best vs worst routes

### 11.6 Reporting module

Evaluation utilities are implemented in:

- [`reporting.py`](C:\Users\MYTEK\OneDrive\Desktop\skema s2\CAPSTONE\src\cold_chain_ai\evaluation\reporting.py)

## 12. Current Technical Limitations

### 12.1 Processed data refresh

At the current state of the project, the France-only generator has been implemented, but the processed CSV refresh and model retraining may still depend on:

- file locks in `data/processed/`
- the local Python environment state
- dependency availability

### 12.2 Risk predictor

- trained on synthetic / generated operational data
- real-world calibration may differ

### 12.3 Anomaly detector

- rule thresholds are manually chosen
- product-specific calibration is still needed

### 12.4 Delay estimator

- delay remains the hardest prediction task
- point estimates should be interpreted as indicative rather than exact

### 12.5 Routing engine

- route weights are manually defined
- the engine is optimization-based rather than learned from historical “optimal route” labels

### 12.6 Weather API

- live weather depends on API availability and caching
- weather resolution is city-level, not exact road-segment level

## 13. Reproducibility and Main Commands

### 13.1 Generate the France-only datasets

```powershell
python -c "from cold_chain_ai.data.synthetic_shipments import generate_all_datasets; generate_all_datasets()"
```

### 13.2 Retrain all modules

```powershell
python -m cold_chain_ai.pipelines.train_all
```

### 13.3 Run the dashboard

```powershell
streamlit run src/cold_chain_ai/api/dashboard_app.py
```

### 13.4 Generate evaluation artifacts

```powershell
python -m cold_chain_ai.evaluation.reporting
```

## 14. Conclusion

This project delivers a full modular cold-chain intelligence platform combining:

- synthetic but domain-grounded France-only truck logistics data
- four dedicated AI modules
- a unified operational data layer
- real-time weather enrichment
- role-based dashboard interfaces
- explainability and evaluation support

The main technical contribution is the integration of prediction, anomaly logic, delay estimation, and route scoring into one operationally interpretable system for clinical trial transport.

The current strongest engineering direction is the France-only truck model, because it aligns the data with the actual logistics mode and removes unrealistic international truck routes. This makes the platform more coherent, more defensible in a technical report, and much closer to a deployable cold-chain decision-support system.
