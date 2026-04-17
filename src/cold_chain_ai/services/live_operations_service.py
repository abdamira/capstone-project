from __future__ import annotations

import pandas as pd

from cold_chain_ai.data.unified_pipeline import build_live_dashboard_dataset, build_unified_shipment_dataset
from cold_chain_ai.features.feature_views import (
    build_anomaly_feature_view,
    build_delay_feature_view,
    build_live_operations_view,
    build_risk_feature_view,
    build_routing_feature_view,
)


class LiveOperationsService:
    """Provides unified operational and feature-view datasets for the platform."""

    def __init__(self, limit: int | None = None) -> None:
        self.unified_frame = build_unified_shipment_dataset(limit=limit)

    def get_unified_dataset(self) -> pd.DataFrame:
        return self.unified_frame.copy()

    def get_live_dashboard_view(self) -> pd.DataFrame:
        return build_live_operations_view(self.unified_frame)

    def get_feature_views(self) -> dict[str, pd.DataFrame]:
        return {
            "risk": build_risk_feature_view(self.unified_frame),
            "anomaly": build_anomaly_feature_view(self.unified_frame),
            "delay": build_delay_feature_view(self.unified_frame),
            "routing": build_routing_feature_view(self.unified_frame),
            "live_dashboard": build_live_operations_view(self.unified_frame),
        }
