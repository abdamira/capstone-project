# ColdChain-AI 🧊✈️
**AI-Driven Decision Intelligence Platform for Clinical Trial Sample Logistics**

## Problem
Clinical trials depend on transporting biological samples under strict cold-chain conditions.
Any disruption (temperature excursion, flight delay, customs issue) can spoil a sample,
delay the trial, and cost hundreds of thousands of dollars per day.

## System Architecture
```
Data Sources (BTS, Open-Meteo, Synthetic IoT, OurAirports)
        ↓
Data Pipeline (cleaning, feature engineering, sequence building)
        ↓
┌──────────────────────────────────────────────────┐
│              AI Decision Engine                  │
│  Module 1: Risk Prediction (LightGBM ensemble)   │
│  Module 2: Delay Prediction (LGBM + LSTM)        │
│  Module 3: Route Optimizer  (Dijkstra/A*)        │
│  Module 4: Anomaly Detection (IsoForest+AE)      │
└──────────────────────────────────────────────────┘
        ↓
Decision Dashboard (Streamlit)
```

## Project Structure
```
coldchain/
├── data/                        # raw & processed data
├── src/
│   ├── data_pipeline/
│   │   ├── generate_synthetic.py   # synthetic shipment generator
│   │   ├── fetch_weather.py        # Open-Meteo API
│   │   └── preprocess.py           # cleaning & feature engineering
│   ├── models/
│   │   ├── risk_prediction.py      # Module 1 — ensemble ML
│   │   ├── delay_prediction.py     # Module 2 — LGBM + LSTM
│   │   └── anomaly_detection.py    # Module 4 — IsoForest + Autoencoder
│   ├── routing/
│   │   └── route_optimizer.py      # Module 3 — graph optimization
│   └── dashboard/
│       └── app.py                  # Streamlit dashboard
├── notebooks/
│   └── 01_EDA.ipynb
├── tests/
├── requirements.txt
└── README.md
```

## Installation
```bash
git clone https://github.com/your-group/coldchain-ai
cd coldchain-ai
pip install -r requirements.txt
```

## Run
```bash
# Generate synthetic data
python src/data_pipeline/generate_synthetic.py

# Train all models
python src/models/risk_prediction.py
python src/models/delay_prediction.py
python src/models/anomaly_detection.py

# Launch dashboard
streamlit run src/dashboard/app.py
```

## Datasets
| Source | Type | URL |
|--------|------|-----|
| BTS Airline On-Time | Flight delays | https://www.transtats.bts.gov |
| Open-Meteo | Weather per city | https://open-meteo.com/en/docs |
| OurAirports | Airport/route data | https://ourairports.com/data/ |
| Synthetic IoT logs | Temperature sensor | Generated via `generate_synthetic.py` |
| Kaggle Cold-Chain Milk | Real temp logs | https://www.kaggle.com/datasets/u201411546/data-sets-cold-chain-milk |
