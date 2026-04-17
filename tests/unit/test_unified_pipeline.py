from cold_chain_ai.data.unified_pipeline import build_unified_shipment_dataset


def test_unified_pipeline_has_expected_columns() -> None:
    frame = build_unified_shipment_dataset(limit=5)
    expected = {
        "shipment_id",
        "truck_id",
        "route_id",
        "trip_status",
        "cargo_temperature_c",
        "risk_score",
        "delay_probability",
        "recommended_route_id",
        "alert_level",
    }
    assert expected.issubset(set(frame.columns))


def test_unified_pipeline_creates_rows() -> None:
    frame = build_unified_shipment_dataset(limit=5)
    assert len(frame) > 0
