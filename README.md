# Cold-Chain Clinical Trial Decision Intelligence Platform

Modular AI platform for clinical trial sample transportation in cold-chain logistics.

## Core Modules

1. Risk Predictor
2. Anomaly Detector
3. Delay Estimator
4. Routing Optimization Engine

Each module is designed to be trained and evaluated independently, then integrated into a shared decision layer.

## Repository Structure

```text
src/cold_chain_ai/
  api/                     Entry points and integration surfaces
  config/                  Shared settings and constants
  data/                    Dataset metadata and schemas
  evaluation/              Shared evaluation helpers
  features/                Reusable feature engineering code
  models/
    anomaly_detector/      Sensor anomaly models
    delay_estimator/       Delay prediction models
    risk_predictor/        Cold-chain failure risk models
    routing_optimization/  Route scoring and optimization logic
  pipelines/               Training and inference orchestration
  services/                Cross-module integration services
  utils/                   Shared utilities

configs/
  datasets/                Dataset-specific configuration
  models/                  Model hyperparameter configuration

data/
  raw/                     Original datasets
  external/                Third-party or downloaded data
  interim/                 Intermediate cleaned datasets
  processed/               Final model-ready datasets

artifacts/
  models/                  Serialized models
  reports/                 Metrics and generated reports

tests/
  unit/                    Fast isolated tests
  integration/             Multi-module tests
```

## Suggested Mapping Between Datasets and Modules

- Vaccine distribution dataset -> risk predictor
- IoT temperature sensor datasets -> anomaly detector
- Airline / transport / VANET datasets -> delay estimator and routing support
- Quantum-aware cold-chain routing dataset -> routing optimization engine

## Next Steps

1. Add dataset loaders under `src/cold_chain_ai/data/`
2. Add feature builders under `src/cold_chain_ai/features/`
3. Implement one baseline model per module
4. Add evaluation scripts and integration contracts

## Dashboard

The first decision-support interface lives at:

- `src/cold_chain_ai/api/dashboard_app.py`

Run it with:

```text
streamlit run src/cold_chain_ai/api/dashboard_app.py
```

It includes:

- Risk score dashboard
- Optimal route suggestions
- Anomaly alerts with estimated time-to-failure
- Historical performance, carrier comparison, and scenario simulation

## Unified Pipeline

The project is now organized around a unified operational dataset for live cold-chain monitoring.

Core flow:

```text
Sensor / Routing / Refrigeration / Shipment Data
  -> Unified Operational Dataset
  -> Feature Views per Module
  -> Module Predictions
  -> Decision Fusion Layer
  -> Dashboard and Alerts
```

Main files:

- `src/cold_chain_ai/data/unified_pipeline.py`
- `src/cold_chain_ai/data/schemas/unified.py`
- `src/cold_chain_ai/features/feature_views.py`
- `src/cold_chain_ai/services/live_operations_service.py`

To generate synthetic cross-domain feature views for model training:

```text
python -m cold_chain_ai.pipelines.generate_synthetic_feature_views
```
