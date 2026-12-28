from creditguard.health import get_health_status


def test_health_status_is_well_formed() -> None:
    result = get_health_status()
    assert result["service"] == "creditguard"
    assert result["status"] == "ok"
    assert result["version"] == "0.1.0"
