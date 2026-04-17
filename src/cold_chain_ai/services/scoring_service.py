from dataclasses import dataclass


@dataclass(slots=True)
class ShipmentScores:
    risk_score: float
    anomaly_score: float
    delay_score: float


def combine_scores(risk_score: float, anomaly_score: float, delay_score: float) -> ShipmentScores:
    """Simple shared container for module outputs prior to integration logic."""
    return ShipmentScores(
        risk_score=risk_score,
        anomaly_score=anomaly_score,
        delay_score=delay_score,
    )

