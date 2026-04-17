from cold_chain_ai.api.main import healthcheck


def test_healthcheck_returns_ok() -> None:
    payload = healthcheck()
    assert payload["status"] == "ok"

