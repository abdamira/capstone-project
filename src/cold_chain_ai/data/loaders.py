from __future__ import annotations

import pandas as pd

from cold_chain_ai.data.catalog import ANOMALY_FEATURES, DELAY_FEATURES, RISK_FEATURES, ROUTING_FEATURES


def load_risk_features() -> pd.DataFrame:
    return pd.read_csv(RISK_FEATURES.resolve())


def load_anomaly_features() -> pd.DataFrame:
    return pd.read_csv(ANOMALY_FEATURES.resolve())


def load_delay_features() -> pd.DataFrame:
    return pd.read_csv(DELAY_FEATURES.resolve())


def load_routing_features() -> pd.DataFrame:
    return pd.read_csv(ROUTING_FEATURES.resolve())
