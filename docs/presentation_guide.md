# Presentation Guide

## 1. Project Story

The platform is designed for clinical trial sample transportation in cold-chain logistics.
Its purpose is to support pharmaceutical operations teams with real-time visibility, early warning, and route-aware decision support.

The system is built around four AI modules:

- Risk Predictor
- Anomaly Detector
- Delay Estimator
- Routing Optimization Engine

These modules are trained separately, but they are integrated through a unified operational dataset and a shared dashboard layer.

## 2. End-to-End Logic

### Step 1. Collect source data

The project combines multiple datasets because no single public dataset covers the full cold-chain process.

- Vaccine distribution and temperature logging data
- IoT sensor anomaly data
- delay / route context data
- routing optimization data

### Step 2. Create a unified operational view

The raw and cleaned datasets are mapped into one operational shipment structure with:

- shipment ID
- truck ID
- route ID
- sensor serial
- trip status
- environmental conditions
- refrigeration state
- shipment constraints
- route context

This unified view is described in:

- `src/cold_chain_ai/data/schemas/unified.py`
- `src/cold_chain_ai/data/unified_pipeline.py`

### Step 2A. Apply advanced data engineering

To make the dashboard and integrated system more realistic, the unified pipeline now performs:

- data augmentation
- cross-domain feature mapping
- probabilistic sampling

#### Data augmentation

We inject realistic operational scenario shocks such as:

- weather escalation
- congestion pressure
- refrigeration degradation
- sensor drift

This increases variability without creating unrealistic values.

#### Cross-domain feature mapping

We link features from different subsystem datasets using shared intermediate descriptors:

- route key
- weather band
- route complexity band
- shipment sensitivity band

This lets us map transport, sensor, and route context into one shipment-level profile.

#### Probabilistic sampling

We sample route and subsystem records using empirical distributions instead of arbitrary random combinations.
For example, route seeds are sampled according to observed route frequency, and companion records are drawn from compatible risk, delay, and anomaly pools.

### Step 2B. Reconstruct full synthetic shipment profiles

Each simulated shipment is reconstructed by combining:

- environmental conditions
- transport characteristics
- sensor behavior
- route context

The reconstruction engine is implemented in:

- `src/cold_chain_ai/data/synthetic_shipments.py`

This produces realistic synthetic unified shipments that are then used by the dashboard layer.

### Step 2C. Materialize module-ready synthetic datasets

From the unified synthetic shipment profiles, we generate module-ready feature tables:

- `features_risk.csv`
- `features_delay.csv`
- `features_routing.csv`
- `features_anomaly.csv`

These are written into `data/processed/` by:

- `src/cold_chain_ai/pipelines/generate_synthetic_feature_views.py`

Because the data catalog checks `data/processed/` first, the models can be trained on these synthetic cross-domain datasets after generation.

### Step 3. Create module-specific feature views

The unified dataset is split into feature views so that each model sees only the variables relevant to its task.

- Risk features -> shipment + route + weather + thermal context
- Anomaly features -> sensor behavior and deviation patterns
- Delay features -> route duration and operational risk context
- Routing features -> route candidates plus predicted upstream risks

This logic is implemented in:

- `src/cold_chain_ai/features/feature_views.py`

### Step 4. Train each module independently

Each module is implemented as an independent baseline:

- Risk Predictor -> binary classification
- Anomaly Detector -> anomaly scoring with threshold-based labeling
- Delay Estimator -> regression plus delay-threshold classification for presentation
- Routing Optimization -> multi-objective route scoring

### Step 5. Fuse outputs into actionable intelligence

The module outputs are transformed into operations-facing dashboard views:

- risk score dashboard
- anomaly alerts
- route recommendations
- strategic planning summaries

This is handled by:

- `src/cold_chain_ai/services/intelligence_service.py`

## 3. How To Explain The Results Module by Module

## Risk Predictor

### Objective

Predict whether a shipment is likely to experience cold-chain failure or spoilage.

### Inputs

- distance
- route duration
- delay
- weather risk
- customs risk
- airline reliability
- temperature statistics
- excursion rate

### Method

An ensemble classifier combines multiple models to produce a robust probability score.

### Presentation Results

Use:

- accuracy
- precision
- recall
- F1-score
- ROC-AUC
- confusion matrix
- ROC curve
- class distribution

### Interpretation

- Accuracy explains overall correctness
- Precision explains how reliable the positive spoilage alerts are
- Recall explains how many true risky shipments were captured
- ROC-AUC explains separability between safe and risky shipments

## Anomaly Detector

### Objective

Detect unusual sensor behavior before the shipment fully fails.

### Inputs

- cargo temperature
- rolling mean
- rolling standard deviation
- deviation from expected band
- normalized deviation

### Method

Isolation Forest is used to score unusual sensor patterns.
A threshold converts anomaly scores into anomaly / non-anomaly labels for evaluation.

### Presentation Results

Use:

- accuracy
- precision
- recall
- F1-score
- ROC-AUC
- confusion matrix
- ROC curve
- class distribution

### Interpretation

This module acts as an early warning system.
High recall is especially useful because missing an anomaly can be more costly than investigating a false alert.

## Delay Estimator

### Objective

Estimate expected delay and identify shipments likely to exceed a critical delay threshold.

### Data Source

The delay model is trained from:

- `features_delay.csv`

In the current project layout, this is resolved by the data catalog from either:

- `data/processed/features_delay.csv`
- `data/interim/features_delay.csv`
- `archive/legacy_prototype/coldchain/data/features_delay.csv`

The current working dataset came from the cleaned cold-chain prototype feature store.

### Inputs

- distance
- route duration
- weather risk
- customs risk
- carrier reliability

### Method

The improved version uses two heads:

- a regression model for expected delay hours
- a separate classifier for `delay > 6h`

This is better than thresholding the regressor output because the classifier is trained directly on the imbalanced critical-delay objective.

### Feature Engineering

The delay model uses both raw and engineered features:

- raw route and operational features from `features_delay.csv`
- `distance_per_hour`
- `route_complexity`
- `risk_pressure`
- `reliability_gap`
- `winter_peak_flag`
- `month_sin`, `month_cos`
- interaction features such as `distance_x_weather`

### Presentation Results

Use:

- MAE
- RMSE
- accuracy for `delay > 6h`
- precision
- recall
- F1-score
- ROC-AUC
- confusion matrix
- ROC curve
- class distribution

### Interpretation

- MAE and RMSE explain numeric delay prediction quality
- the binary metrics explain operational usefulness for escalation decisions
- the classifier probabilities are now the proper source for ROC and confusion-matrix analysis

## Routing Optimization Engine

### Objective

Recommend routes that balance speed, stability, and operational risk.

### Inputs

- route distance
- planned duration
- weather risk
- customs risk
- route reliability context
- upstream risk and delay signals

### Method

The routing engine uses a weighted composite score instead of a classical classifier.
Because of that, confusion matrix and ROC are not the most natural evaluation tools unless a ground-truth optimal route label exists.

### Presentation Results

Use:

- route score distribution
- risk vs distance trade-off scatter
- top recommended routes
- average route score

### Interpretation

This module is best explained as a decision optimization problem, not just a classification problem.

## 4. Dashboard Data Logic

The dashboard does not show all trucks at all times.

### Rule

Only active operational states should appear:

- `in_transit`
- `at_checkpoint`
- `delayed`
- `risk_alert`

Hidden from the live dashboard:

- `idle`
- `assigned`
- `completed`

### Why this logic matters

This keeps the dashboard operational instead of noisy.
The user sees only the vehicles and shipments that require monitoring.

## 5. Risk Threshold Logic

The platform uses four operational levels:

- `0.00 - 0.30` -> safe
- `0.30 - 0.50` -> watch
- `0.50 - 0.70` -> high
- `0.70 - 1.00` -> critical

This is better than a simple green/red threshold because it provides early warning before the shipment becomes critical.

## 6. How The Dashboard Was Built

### Input layer

The dashboard reads the unified shipment dataset.

### Transformation layer

It derives:

- risk dashboard table
- route recommendation table
- anomaly alert table
- historical planning summaries
- carrier comparison summaries

### Logic layer

The dashboard combines:

- module predictions
- route metadata
- trip status filtering
- threshold-based alert coloring
- simple scenario simulation controls

### Output layer

The user sees:

- shipment risk overview
- route alternatives
- anomaly alerts with estimated time-to-failure
- strategic decision support views

## 7. Files To Mention In Presentation

- `src/cold_chain_ai/data/unified_pipeline.py`
- `src/cold_chain_ai/features/feature_views.py`
- `src/cold_chain_ai/models/...`
- `src/cold_chain_ai/services/intelligence_service.py`
- `src/cold_chain_ai/api/dashboard_app.py`
- `src/cold_chain_ai/evaluation/reporting.py`

## 8. How To Generate Presentation Artifacts

Run:

```text
python -m cold_chain_ai.pipelines.generate_presentation_artifacts
```

This generates module-level metrics and figures inside:

- `artifacts/reports/risk_predictor/`
- `artifacts/reports/anomaly_detector/`
- `artifacts/reports/delay_estimator/`
- `artifacts/reports/routing_optimization/`
