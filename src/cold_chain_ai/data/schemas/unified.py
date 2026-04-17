from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


TripStatus = Literal[
    "idle",
    "assigned",
    "in_transit",
    "at_checkpoint",
    "delayed",
    "risk_alert",
    "completed",
]


AlertLevel = Literal["safe", "watch", "high", "critical"]


@dataclass(slots=True)
class UnifiedShipmentRecord:
    shipment_id: str
    truck_id: str
    route_id: str
    sensor_serial: str
    timestamp: datetime
    trip_status: TripStatus
    origin: str
    destination: str
    checkpoint: str | None
    ambient_temperature_c: float
    cargo_temperature_c: float
    humidity_pct: float
    vibration_index: float
    door_open_count: int
    battery_level_pct: float
    cooling_health_score: float
    distance_km: float
    remaining_distance_km: float
    planned_duration_h: float
    elapsed_duration_h: float
    eta_delay_h: float
    weather_risk: float
    traffic_risk: float
    customs_risk: float
    carrier_reliability: float
    package_type: str
    sample_type: str
    min_allowed_temp_c: float
    max_allowed_temp_c: float
    anomaly_score: float = 0.0
    risk_score: float = 0.0
    delay_probability: float = 0.0
    recommended_route_id: str | None = None
    alert_level: AlertLevel = "safe"
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class LiveDecisionRecord:
    shipment_id: str
    truck_id: str
    route_id: str
    trip_status: TripStatus
    alert_level: AlertLevel
    anomaly_detected: bool
    current_temperature_c: float
    allowed_temperature_band: str
    risk_score: float
    delay_probability: float
    eta_delay_h: float
    recommended_route_id: str | None
    recommended_action: str
    last_update_at: datetime


