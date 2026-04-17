from cold_chain_ai.services.scoring_service import combine_scores


def test_combine_scores_preserves_values() -> None:
    scores = combine_scores(0.2, 0.3, 0.4)
    assert scores.risk_score == 0.2
    assert scores.anomaly_score == 0.3
    assert scores.delay_score == 0.4
