"""Comprehensive tests for CreditGuard Day 5 FastAPI + SQLite integration.

All ML artifacts and transaction payloads in this module are tiny synthetic in-memory
fixtures created inside pytest tmp_path directories solely to test startup loading,
SQLite persistence, schema validation, pagination, dashboard aggregation, request IDs,
and error handling. They are NOT real transactions or model-performance evidence.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from creditguard.api.main import create_app
from creditguard.config import Settings
from creditguard.data import ULB_FEATURE_COLUMNS, ULB_PCA_COLUMNS, ULB_REQUIRED_COLUMNS
from creditguard.data.splitter import split_chronologically
from creditguard.db import (
    DatabaseError,
    TransactionRepository,
    get_connection,
    initialize_database,
)
from creditguard.ml.anomaly import (
    ANOMALY_MODEL_VERSION,
    ANOMALY_SCORE_TYPE,
    build_isolation_forest_pipeline,
    extract_legitimate_training_features,
    fit_anomaly_normalizer,
    fit_feature_reference_stats,
    score_raw_anomaly,
)
from creditguard.ml.artifacts import MODEL_VERSION, save_model_artifact
from creditguard.ml.features import extract_features_and_metadata
from creditguard.ml.models import build_random_forest_pipeline, fit_model_with_warning_capture
from creditguard.ml.risk_artifacts import RISK_ENGINE_VERSION, save_risk_artifact
from creditguard.ml.risk_engine import (
    COMPOSITE_SCORE_TYPE,
    SUPERVISED_RESCALED_SCORE_TYPE,
    RiskBandConfig,
    RiskWeights,
)


def _make_synthetic_dataset(rows: int = 180, *, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = np.arange(rows, dtype=float) * 10.0
    y = np.zeros(rows, dtype=int)
    for idx in (8, 22, 40, 62, 85, 108, 130, 150, 168):
        if idx < rows:
            y[idx] = 1
    data: dict[str, np.ndarray] = {"Time": times}
    for col in ULB_PCA_COLUMNS:
        data[col] = rng.normal(0.0, 1.0, size=rows)
    data["V14"] = data["V14"] - 5.0 * y
    data["V17"] = data["V17"] - 4.5 * y
    data["V4"] = data["V4"] + 3.5 * y
    data["Amount"] = np.round(rng.uniform(5.0, 120.0, size=rows), 2)
    data["Class"] = y
    return pd.DataFrame(data, columns=list(ULB_REQUIRED_COLUMNS))


def _build_synthetic_artifacts(models_dir: Path) -> tuple[Settings, dict[str, float]]:
    df = _make_synthetic_dataset(180, seed=42)
    split = split_chronologically(df, group_boundary_timestamps=True)
    x_train, y_train, _ = extract_features_and_metadata(split.train)
    fit_rf = fit_model_with_warning_capture(
        build_random_forest_pipeline(n_estimators=20, max_depth=6, random_state=42, n_jobs=1),
        x_train,
        y_train,
    )
    rf_meta = {
        "model_version": MODEL_VERSION,
        "model_key": "random_forest",
        "model_name": "Random Forest (balanced_subsample)",
        "training_variant": "original",
        "random_state": 42,
        "feature_names": list(ULB_FEATURE_COLUMNS),
        "feature_order": list(ULB_FEATURE_COLUMNS),
        "target_column": "Class",
        "metadata_columns": ["original_row_id"],
        "selected_threshold": 0.30,
        "threshold_selection_split": "validation_only",
        "score_type": "uncalibrated_class_weighted_score",
        "is_calibrated_probability": False,
    }
    sup_name = "supervised_v1.0.0_random_forest_original.joblib"
    save_model_artifact(fit_rf.estimator, rf_meta, models_dir / sup_name)

    x_legit, _, _ = extract_legitimate_training_features(split.train)
    iso_pipe = build_isolation_forest_pipeline(
        n_estimators=30, max_samples=64, random_state=42, n_jobs=1
    )
    iso_pipe.fit(x_legit)
    normalizer = fit_anomaly_normalizer(score_raw_anomaly(iso_pipe, x_legit))
    feature_stats = fit_feature_reference_stats(x_legit)
    risk_meta = {
        "risk_engine_version": RISK_ENGINE_VERSION,
        "anomaly_model_version": ANOMALY_MODEL_VERSION,
        "feature_names": list(ULB_FEATURE_COLUMNS),
        "feature_order": list(ULB_FEATURE_COLUMNS),
        "target_column": "Class",
        "metadata_columns": ["original_row_id"],
        "training_population": "train_legitimate_only",
        "anomaly_score_type": ANOMALY_SCORE_TYPE,
        "supervised_score_type": SUPERVISED_RESCALED_SCORE_TYPE,
        "composite_score_type": COMPOSITE_SCORE_TYPE,
        "is_calibrated_probability": False,
        "normalizer": normalizer.to_dict(),
        "feature_reference_stats": feature_stats.to_dict(),
        "risk_weights": RiskWeights().to_dict(),
        "risk_bands": RiskBandConfig().to_dict(),
    }
    risk_name = "risk_engine_v1.0.0_isolation_forest.joblib"
    save_risk_artifact(iso_pipe, risk_meta, models_dir / risk_name)

    settings = Settings(
        env="test",
        ulb_dataset_path=models_dir.parent / "missing.csv",
        model_dir=models_dir,
        db_path=models_dir.parent / "test_creditguard.db",
        supervised_artifact_filename=sup_name,
        risk_artifact_filename=risk_name,
    )
    sample_features = {col: float(split.test.iloc[0][col]) for col in ULB_FEATURE_COLUMNS}
    return settings, sample_features


def _fraud_like_features(base: dict[str, float]) -> dict[str, float]:
    out = dict(base)
    out["V14"] = -12.0
    out["V17"] = -11.0
    out["V4"] = 9.0
    out["Amount"] = 450.0
    return out


def test_startup_loads_artifacts_once_and_exposes_model_info(tmp_path: Path) -> None:
    settings, _ = _build_synthetic_artifacts(tmp_path / "models")
    app = create_app(settings)

    with TestClient(app) as client:
        assert app.state.active_model_loaded is True
        assert app.state.database_ready is True
        assert settings.db_path.is_file()

        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["active_model_loaded"] is True
        assert health.json()["database_present"] is True

        info_res = client.get("/api/v1/model/info")
        assert info_res.status_code == 200
        info = info_res.json()
        assert info["supervised_model"]["model_version"] == MODEL_VERSION
        assert info["supervised_model"]["selected_threshold"] == pytest.approx(0.30)
        assert info["supervised_model"]["is_calibrated_probability"] is False
        assert info["anomaly_model"]["training_population"] == "train_legitimate_only"
        assert info["anomaly_model"]["is_calibrated_probability"] is False
        assert info["risk_engine"]["weights"]["supervised_weight"] == pytest.approx(0.70)
        assert info["risk_engine"]["weights"]["anomaly_weight"] == pytest.approx(0.30)
        assert info["risk_engine"]["risk_bands"]["medium_threshold"] == pytest.approx(30.0)
        assert info["risk_engine"]["risk_bands"]["high_threshold"] == pytest.approx(60.0)
        assert info["risk_engine"]["feature_count"] == 30
        assert info["risk_engine"]["is_calibrated_probability"] is False

        # Empty dashboard summary works cleanly.
        dash = client.get("/api/v1/dashboard/summary")
        assert dash.status_code == 200
        d_json = dash.json()
        assert d_json["total_transactions"] == 0
        assert d_json["total_assessments"] == 0
        assert d_json["band_counts"] == {"Low": 0, "Medium": 0, "High": 0}
        assert d_json["average_risk_score"] is None
        assert d_json["top_reason_codes"] == []
        assert d_json["is_calibrated_probability"] is False


def test_single_batch_persistence_pagination_detail_and_summary(tmp_path: Path) -> None:
    settings, sample = _build_synthetic_artifacts(tmp_path / "models")
    app = create_app(settings)

    with TestClient(app) as client:
        # Single score + custom X-Request-ID echo
        single_res = client.post(
            "/api/v1/transactions/score",
            json={"features": sample, "external_ref": "tx-001"},
            headers={"X-Request-ID": "req-single-123"},
        )
        assert single_res.status_code == 201
        assert single_res.headers["X-Request-ID"] == "req-single-123"
        single = single_res.json()
        assert single["transaction_id"] == 1
        assert single["external_ref"] == "tx-001"
        assert single["source"] == "api_single"
        assert single["request_id"] == "req-single-123"
        assert single["is_calibrated_probability"] is False
        assert single["supervised_weight"] == pytest.approx(0.70)
        assert single["anomaly_weight"] == pytest.approx(0.30)
        assert len(single["features"]) == 30
        assert len(single["reason_codes"]) >= 1
        assert 0.0 <= single["risk_score"] <= 100.0
        assert single["risk_band"] in {"Low", "Medium", "High"}

        # Batch score (3 records including one strong synthetic outlier)
        batch_payload = {
            "transactions": [
                {"features": sample, "external_ref": "tx-002"},
                {"features": _fraud_like_features(sample), "external_ref": "tx-003"},
                {"features": {**sample, "Amount": 0.0}, "external_ref": "tx-004"},
            ]
        }
        batch_res = client.post(
            "/api/v1/transactions/score/batch",
            json=batch_payload,
            headers={"X-Request-ID": "req-batch-456"},
        )
        assert batch_res.status_code == 201
        batch = batch_res.json()
        assert batch["count"] == 3
        assert sum(batch["band_counts"].values()) == 3
        assert len(batch["items"]) == 3

        # Pagination (newest-first)
        page_1 = client.get("/api/v1/transactions?limit=2&offset=0")
        assert page_1.status_code == 200
        p1 = page_1.json()
        assert p1["total"] == 4
        assert p1["limit"] == 2
        assert p1["offset"] == 0
        assert [i["transaction_id"] for i in p1["items"]] == [4, 3]

        page_2 = client.get("/api/v1/transactions?limit=2&offset=2")
        assert page_2.status_code == 200
        assert [i["transaction_id"] for i in page_2.json()["items"]] == [2, 1]

        # Band filter
        first_band = single["risk_band"]
        filtered = client.get(f"/api/v1/transactions?risk_band={first_band}")
        assert filtered.status_code == 200
        assert all(item["risk_band"] == first_band for item in filtered.json()["items"])

        # Invalid band filter rejected
        assert client.get("/api/v1/transactions?risk_band=Critical").status_code == 422

        # Detail endpoint + 404
        detail = client.get("/api/v1/transactions/3")
        assert detail.status_code == 200
        assert detail.json()["external_ref"] == "tx-003"
        assert detail.json()["features"]["V14"] == pytest.approx(-12.0)

        missing = client.get("/api/v1/transactions/9999")
        assert missing.status_code == 404
        assert missing.json()["error"] == "not_found"
        assert "X-Request-ID" in missing.headers

        # Dashboard summary reflects all 4 persisted transactions
        dash = client.get("/api/v1/dashboard/summary")
        assert dash.status_code == 200
        d = dash.json()
        assert d["total_transactions"] == 4
        assert d["total_assessments"] == 4
        assert sum(d["band_counts"].values()) == 4
        assert d["average_risk_score"] is not None
        assert d["max_risk_score"] is not None
        assert d["latest_scored_at"] is not None
        assert len(d["top_reason_codes"]) >= 1
        assert d["active_model_loaded"] is True
        assert d["active_model_versions"]["risk_engine_version"] == RISK_ENGINE_VERSION

        # Verify SQLite WAL mode and tables directly
        with sqlite3.connect(str(settings.db_path)) as conn:
            tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
            ra_count = conn.execute("SELECT COUNT(*) FROM risk_assessments").fetchone()[0]
            assert tx_count == 4
            assert ra_count == 4


def test_strict_30_feature_validation_rejects_malformed_inputs(tmp_path: Path) -> None:
    settings, sample = _build_synthetic_artifacts(tmp_path / "models")
    app = create_app(settings)

    with TestClient(app) as client:
        # Missing feature
        missing = dict(sample)
        del missing["V10"]
        r = client.post("/api/v1/transactions/score", json={"features": missing})
        assert r.status_code == 422
        assert r.json()["error"] == "validation_error"
        assert "X-Request-ID" in r.headers

        # Extra unexpected field & prohibited PAN/Class
        for extra_key, extra_val in (("extra_field", 1.0), ("Class", 1), ("PAN", "4111-SECRET")):
            extra = dict(sample)
            extra[extra_key] = extra_val
            r = client.post("/api/v1/transactions/score", json={"features": extra})
            assert r.status_code == 422
            assert "4111-SECRET" not in r.text

        # Boolean values rejected (True/False must not coerce to 1.0/0.0)
        bool_feat: dict[str, Any] = dict(sample)
        bool_feat["V1"] = True
        r_bool = client.post("/api/v1/transactions/score", json={"features": bool_feat})
        assert r_bool.status_code == 422

        bool_amt: dict[str, Any] = dict(sample)
        bool_amt["Amount"] = False
        r_bool_amt = client.post("/api/v1/transactions/score", json={"features": bool_amt})
        assert r_bool_amt.status_code == 422

        # Non-numeric string & None rejected
        str_feat: dict[str, Any] = dict(sample)
        str_feat["V2"] = "12.3"
        assert (
            client.post("/api/v1/transactions/score", json={"features": str_feat}).status_code
            == 422
        )

        none_feat: dict[str, Any] = dict(sample)
        none_feat["V3"] = None
        assert (
            client.post("/api/v1/transactions/score", json={"features": none_feat}).status_code
            == 422
        )

        # Negative Time / Amount rejected
        neg_time = dict(sample)
        neg_time["Time"] = -1.0
        assert (
            client.post("/api/v1/transactions/score", json={"features": neg_time}).status_code
            == 422
        )

        neg_amt = dict(sample)
        neg_amt["Amount"] = -0.01
        assert (
            client.post("/api/v1/transactions/score", json={"features": neg_amt}).status_code
            == 422
        )

        # Raw JSON NaN / Infinity / -Infinity rejected
        for bad_token in ("NaN", "Infinity", "-Infinity"):
            raw_json = json.dumps({"features": dict(sample)}).replace(
                f'"V5": {sample["V5"]}',
                f'"V5": {bad_token}',
                1,
            )
            r_nan = client.post(
                "/api/v1/transactions/score",
                content=raw_json,
                headers={"Content-Type": "application/json"},
            )
            assert r_nan.status_code == 422

        # Empty batch rejected
        assert (
            client.post("/api/v1/transactions/score/batch", json={"transactions": []}).status_code
            == 422
        )


def test_startup_artifact_failure_returns_degraded_health_and_503(tmp_path: Path) -> None:
    settings = Settings(
        env="test",
        ulb_dataset_path=tmp_path / "missing.csv",
        model_dir=tmp_path / "no_models",
        db_path=tmp_path / "ok.db",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        assert app.state.active_model_loaded is False
        health = client.get("/api/v1/health")
        assert health.status_code == 503
        assert health.json()["status"] == "degraded"
        assert health.json()["active_model_loaded"] is False

        info = client.get("/api/v1/model/info")
        assert info.status_code == 503
        assert info.json()["error"] == "model_unavailable"

        # Scoring returns clean 503 without tracebacks
        sample = {col: 0.0 for col in ULB_FEATURE_COLUMNS}
        score = client.post("/api/v1/transactions/score", json={"features": sample})
        assert score.status_code == 503
        assert score.json()["error"] == "model_unavailable"
        assert "Traceback" not in score.text


def test_database_failure_returns_503_and_batch_rolls_back_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Atomic rollback test on repository level: second item fails CHECK(risk_band ...)
    db_path = tmp_path / "rollback.db"
    initialize_database(db_path)
    repo = TransactionRepository(db_path)
    valid_features = {col: 0.0 for col in ULB_FEATURE_COLUMNS}
    base_item: dict[str, Any] = {
        "external_ref": "ok-1",
        "source": "api_batch",
        "features": valid_features,
        "created_at": "2027-01-01T00:00:00+00:00",
        "raw_rf_score": 0.1,
        "supervised_score": 10.0,
        "raw_anomaly_score": 0.4,
        "anomaly_score": 20.0,
        "risk_score": 13.0,
        "risk_band": "Low",
        "human_review_recommendation": "Retain in queue.",
        "outside_train_time_range": False,
        "reason_codes": [],
        "supervised_model_version": MODEL_VERSION,
        "anomaly_model_version": ANOMALY_MODEL_VERSION,
        "risk_engine_version": RISK_ENGINE_VERSION,
        "supervised_weight": 0.70,
        "anomaly_weight": 0.30,
        "medium_threshold": 30.0,
        "high_threshold": 60.0,
        "score_type": COMPOSITE_SCORE_TYPE,
        "scored_at": "2027-01-01T00:00:00+00:00",
        "request_id": "req-rollback",
    }
    bad_item = dict(base_item)
    bad_item["risk_band"] = "INVALID_BAND"
    with pytest.raises(DatabaseError):
        repo.save_scored_batch([base_item, bad_item])
    _, total = repo.list_transactions()
    assert total == 0

    # 2. API returns sanitized 503 on database operational failure
    settings, _ = _build_synthetic_artifacts(tmp_path / "models")
    app = create_app(settings)
    with TestClient(app) as client:

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise DatabaseError("SQLite database operation failed.")

        monkeypatch.setattr(app.state.repository, "list_transactions", _boom)
        res = client.get("/api/v1/transactions")
        assert res.status_code == 503
        assert res.json()["error"] == "database_unavailable"
        assert "Traceback" not in res.text
        assert "X-Request-ID" in res.headers


def test_day5_hardening_regressions(tmp_path: Path) -> None:
    settings, sample = _build_synthetic_artifacts(tmp_path / "models")

    # 1. Config/artifact weight and threshold mismatch rejected at startup (degraded HTTP 503).
    mismatch_weight_settings = settings.model_copy(update={"weight_rf": 0.60, "weight_iso": 0.40})
    app_mw = create_app(mismatch_weight_settings)
    with TestClient(app_mw) as client:
        assert app_mw.state.active_model_loaded is False
        h = client.get("/api/v1/health")
        assert h.status_code == 503
        assert h.json()["status"] == "degraded"
        assert client.get("/api/v1/model/info").status_code == 503

    mismatch_band_settings = settings.model_copy(
        update={"medium_risk_threshold": 35.0, "high_risk_threshold": 65.0}
    )
    app_mb = create_app(mismatch_band_settings)
    with TestClient(app_mb) as client:
        assert app_mb.state.active_model_loaded is False
        h = client.get("/api/v1/health")
        assert h.status_code == 503
        assert h.json()["status"] == "degraded"

    # 2. Extremely large integer overflow returns HTTP 422, and batch > 500 returns HTTP 422.
    app = create_app(settings)
    with TestClient(app) as client:
        huge_int = "1" + ("0" * 400)
        raw_json = json.dumps({"features": dict(sample)}).replace(
            f'"V5": {sample["V5"]}',
            f'"V5": {huge_int}',
            1,
        )
        r_overflow = client.post(
            "/api/v1/transactions/score",
            content=raw_json,
            headers={"Content-Type": "application/json"},
        )
        assert r_overflow.status_code == 422
        assert r_overflow.json()["error"] == "validation_error"

        oversized_batch = {"transactions": [{"features": sample} for _ in range(501)]}
        r_batch = client.post("/api/v1/transactions/score/batch", json=oversized_batch)
        assert r_batch.status_code == 422
        assert r_batch.json()["error"] == "validation_error"

    # 3. SQLite WAL mode verified explicitly.
    wal_db = tmp_path / "wal_check.db"
    initialize_database(wal_db)
    with sqlite3.connect(str(wal_db)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

    # 4. Non-SQLite exception inside get_connection rolls back explicitly and propagates.
    with pytest.raises(ValueError, match="boom"), get_connection(wal_db) as conn:
        conn.execute(
            "INSERT INTO transactions "
            "(external_ref, source, feature_time, amount, features_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("rb", "test", 0.0, 1.0, "{}", "2027-01-01T00:00:00+00:00"),
        )
        raise ValueError("boom")
    with sqlite3.connect(str(wal_db)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        assert count == 0

    # 5. Corrupt joblib artifact fails safely at startup (degraded HTTP 503, no traceback).
    corrupt_dir = tmp_path / "corrupt_models"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    sup_src = settings.supervised_artifact_path
    (corrupt_dir / settings.supervised_artifact_filename).write_bytes(sup_src.read_bytes())
    (corrupt_dir / settings.risk_artifact_filename).write_bytes(b"not-a-valid-joblib-pickle")
    corrupt_settings = settings.model_copy(
        update={"model_dir": corrupt_dir, "db_path": tmp_path / "corrupt.db"}
    )
    app_corrupt = create_app(corrupt_settings)
    with TestClient(app_corrupt) as client:
        assert app_corrupt.state.active_model_loaded is False
        hc = client.get("/api/v1/health")
        assert hc.status_code == 503
        assert hc.json()["status"] == "degraded"
        sc = client.post("/api/v1/transactions/score", json={"features": sample})
        assert sc.status_code == 503
        assert sc.json()["error"] == "model_unavailable"
        assert "Traceback" not in sc.text
