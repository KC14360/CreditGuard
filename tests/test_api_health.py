"""Tests for FastAPI health, metadata, and sanitized error handling."""

from pathlib import Path

from fastapi.testclient import TestClient

from creditguard.api.main import create_app
from creditguard.config import Settings


def _make_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        env="test",
        ulb_dataset_path=tmp_path / "missing_creditcard.csv",
        db_path=tmp_path / "missing.db",
    )
    app = create_app(settings)
    return TestClient(app)


def test_root_info_endpoint(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "creditguard"
    assert payload["health_url"] == "/api/v1/health"
    assert "Independent POC" in payload["disclaimer"]
    assert "X-Request-ID" in response.headers


def test_health_endpoint_reports_local_readiness(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "creditguard"
    assert payload["status"] == "ok"
    assert payload["environment"] == "test"
    assert payload["dataset_present"] is False
    assert payload["database_present"] is False
    assert payload["active_model_loaded"] is False
    assert "Beast Insights" in payload["disclaimer"]


def test_unhandled_error_does_not_leak_traceback(tmp_path: Path) -> None:
    settings = Settings(
        env="test",
        ulb_dataset_path=tmp_path / "missing_creditcard.csv",
        db_path=tmp_path / "missing.db",
    )
    app = create_app(settings)

    @app.get("/api/v1/_boom")
    def _boom() -> None:
        raise RuntimeError("sensitive internal detail")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/api/v1/_boom")
    assert response.status_code == 500
    payload = response.json()
    assert payload["error"] == "internal_server_error"
    assert "Traceback" not in response.text
    assert "sensitive internal detail" not in response.text
    assert payload["request_id"] == response.headers["X-Request-ID"]
