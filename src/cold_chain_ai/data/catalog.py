from dataclasses import dataclass
from pathlib import Path

from cold_chain_ai.config.settings import PATHS


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str
    filename: str
    description: str

    def resolve(self) -> Path:
        candidates = []
        if self.name == "anomaly_features":
            candidates.append(PATHS.data_processed / "features_anomaly_real.csv")
        candidates.extend(
            [
                PATHS.data_processed / self.filename,
                PATHS.data_interim / self.filename,
                PATHS.legacy_feature_store / self.filename,
                PATHS.archived_legacy_feature_store / self.filename,
                PATHS.data_raw / self.filename,
                PATHS.root / self.filename,
            ]
        )
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(
            f"Could not resolve dataset '{self.name}'. Checked: "
            + ", ".join(str(path) for path in candidates)
        )


RISK_FEATURES = DatasetSpec(
    name="risk_features",
    filename="features_risk.csv",
    description="Shipment-level cold-chain risk training dataset.",
)

ANOMALY_FEATURES = DatasetSpec(
    name="anomaly_features",
    filename="features_anomaly.csv",
    description="Sensor-level anomaly detection training dataset.",
)

DELAY_FEATURES = DatasetSpec(
    name="delay_features",
    filename="features_delay.csv",
    description="Shipment-level delay estimation training dataset.",
)

ROUTING_FEATURES = DatasetSpec(
    name="routing_features",
    filename="features_routing.csv",
    description="Route-level optimization support dataset.",
)
