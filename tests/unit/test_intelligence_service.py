from cold_chain_ai.services.intelligence_service import LogisticsIntelligenceService


def test_risk_category_thresholds() -> None:
    service = LogisticsIntelligenceService.__new__(LogisticsIntelligenceService)
    assert service._risk_category(0.2) == "LOW"
    assert service._risk_category(0.4) == "MODERATE"
    assert service._risk_category(0.7) == "HIGH"
    assert service._risk_category(0.85) == "CRITICAL"


def test_route_confidence_bands() -> None:
    service = LogisticsIntelligenceService.__new__(LogisticsIntelligenceService)
    assert service._route_confidence(0.1) == "+/- 4%"
    assert service._route_confidence(0.3) == "+/- 7%"
    assert service._route_confidence(0.5) == "+/- 11%"
