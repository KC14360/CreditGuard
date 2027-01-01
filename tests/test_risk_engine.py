"""Unit, leakage, determinism, and artifact tests for CreditGuard Day 4 risk engine.

All fixtures in this module are tiny synthetic in-memory DataFrames created solely
to test Isolation Forest training boundaries, normalization, combined risk scoring,
risk bands, human-review recommendations, explainable reason codes, invalid-input
handling, artifact persistence/reload, and end-to-end orchestration. They are NOT
real transactions or model-performance evidence.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from creditguard.data import ULB_FEATURE_COLUMNS, ULB_PCA_COLUMNS, ULB_REQUIRED_COLUMNS
from creditguard.data.splitter import split_chronologically
from creditguard.ml.anomaly import (
    ANOMALY_MODEL_VERSION,
    ANOMALY_SCORE_TYPE,
    DEFAULT_ANOMALY_HIGH_PERCENTILE,
    DEFAULT_ANOMALY_LOW_PERCENTILE,
    AnomalyNormalizer,
    FeatureReferenceStats,
    build_isolation_forest_pipeline,
    extract_legitimate_training_features,
    fit_anomaly_normalizer,
    fit_feature_reference_stats,
    normalize_anomaly_scores,
    score_raw_anomaly,
)
from creditguard.ml.artifacts import MODEL_VERSION, load_model_artifact, save_model_artifact
from creditguard.ml.day4_pipeline import run_day4_pipeline
from creditguard.ml.features import extract_features_and_metadata
from creditguard.ml.models import build_random_forest_pipeline, fit_model_with_warning_capture
from creditguard.ml.risk_artifacts import (
    RISK_ENGINE_VERSION,
    load_risk_artifact,
    save_risk_artifact,
    score_with_risk_artifacts,
)
from creditguard.ml.risk_engine import (
    COMPOSITE_SCORE_TYPE,
    DEFAULT_ANOMALY_WEIGHT,
    DEFAULT_HIGH_BAND_THRESHOLD,
    DEFAULT_MEDIUM_BAND_THRESHOLD,
    DEFAULT_SUPERVISED_WEIGHT,
    SUPERVISED_RESCALED_SCORE_TYPE,
    RiskBandConfig,
    RiskWeights,
    assign_risk_band,
    compute_combined_risk_score,
    generate_reason_codes,
    get_human_review_recommendation,
    normalize_supervised_scores,
    score_transactions_with_risk_engine,
)

FORBIDDEN_PCA_SEMANTIC_TERMS: tuple[str, ...] = (
    "merchant",
    "location",
    "country",
    "device",
    "customer",
    "cardholder",
    "velocity",
    "ip address",
    "geolocation",
    "browser",
    "channel",
)


def _make_synthetic_dataset(rows: int = 200, *, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic separable synthetic ULB-shaped DataFrame for unit tests."""
    rng = np.random.default_rng(seed)
    times = np.arange(rows, dtype=float) * 5.0
    y = np.zeros(rows, dtype=int)
    fraud_indices = [8, 22, 41, 63, 85, 110, 132, 149, 165, 180, 191]
    for idx in fraud_indices:
        if idx < rows:
            y[idx] = 1

    data: dict[str, np.ndarray] = {"Time": times}
    for col in ULB_PCA_COLUMNS:
        data[col] = rng.normal(0.0, 1.0, size=rows)
    data["V14"] = data["V14"] - 5.0 * y
    data["V17"] = data["V17"] - 4.5 * y
    data["V4"] = data["V4"] + 3.5 * y
    data["Amount"] = np.round(rng.uniform(5.0, 150.0, size=rows), 2)
    data["Class"] = y
    return pd.DataFrame(data, columns=list(ULB_REQUIRED_COLUMNS))


def _train_synthetic_day3_rf_artifact(
    df: pd.DataFrame,
    artifact_path: Path,
    *,
    selected_threshold: float = 0.30,
) -> Path:
    """Create a tiny synthetic Day 3 RF artifact matching the exact repository contract."""
    split = split_chronologically(df, group_boundary_timestamps=True)
    x_train, y_train, _ = extract_features_and_metadata(split.train)
    fit_res = fit_model_with_warning_capture(
        build_random_forest_pipeline(n_estimators=20, max_depth=6, random_state=42, n_jobs=1),
        x_train,
        y_train,
    )
    metadata = {
        "model_version": MODEL_VERSION,
        "model_key": "random_forest",
        "model_name": "Random Forest (balanced_subsample)",
        "training_variant": "original",
        "random_state": 42,
        "feature_names": list(ULB_FEATURE_COLUMNS),
        "feature_order": list(ULB_FEATURE_COLUMNS),
        "target_column": "Class",
        "metadata_columns": ["original_row_id"],
        "selected_threshold": selected_threshold,
        "threshold_selection_split": "validation_only",
        "score_type": "uncalibrated_class_weighted_score",
        "is_calibrated_probability": False,
    }
    return save_model_artifact(fit_res.estimator, metadata, artifact_path)


def test_extract_legitimate_training_features_excludes_fraud_and_metadata() -> None:
    df = _make_synthetic_dataset(100)
    df.index = pd.Index(np.arange(500, 600))
    df_copy = df.copy(deep=True)

    x_legit, legit_row_ids, stats = extract_legitimate_training_features(df)

    pd.testing.assert_frame_equal(df, df_copy)
    assert list(x_legit.columns) == list(ULB_FEATURE_COLUMNS)
    assert "Class" not in x_legit.columns
    assert "original_row_id" not in x_legit.columns
    expected_legit_mask = df["Class"] == 0
    assert len(x_legit) == int(expected_legit_mask.sum())
    assert stats["total_training_rows"] == 100
    assert stats["legitimate_training_rows"] == int(expected_legit_mask.sum())
    assert stats["excluded_fraud_rows"] == int((df["Class"] == 1).sum())
    np.testing.assert_array_equal(legit_row_ids, df.index[expected_legit_mask].to_numpy())


def test_extract_legitimate_training_features_rejects_empty_legit_and_bad_inputs() -> None:
    all_fraud = _make_synthetic_dataset(10)
    all_fraud["Class"] = 1
    with pytest.raises(ValueError, match="legitimate"):
        extract_legitimate_training_features(all_fraud)

    prohibited = _make_synthetic_dataset(10)
    prohibited["PAN"] = "should_never_exist"
    with pytest.raises(ValueError, match="Prohibited"):
        extract_legitimate_training_features(prohibited)


def test_isolation_forest_trains_only_on_legitimate_rows_and_ignores_fraud_outliers() -> None:
    base_df = _make_synthetic_dataset(120, seed=7)
    extreme_fraud_df = base_df.copy(deep=True)
    fraud_mask = extreme_fraud_df["Class"] == 1
    extreme_fraud_df.loc[fraud_mask, "Amount"] = 9_999_999.0
    extreme_fraud_df.loc[fraud_mask, "V14"] = -9_999.0

    x_a, _, _ = extract_legitimate_training_features(base_df)
    x_b, _, _ = extract_legitimate_training_features(extreme_fraud_df)

    pipe_a = build_isolation_forest_pipeline(n_estimators=50, random_state=42, n_jobs=1)
    pipe_b = build_isolation_forest_pipeline(n_estimators=50, random_state=42, n_jobs=1)
    pipe_a.fit(x_a)
    pipe_b.fit(x_b)

    x_eval, _, _ = extract_features_and_metadata(base_df)
    raw_a = score_raw_anomaly(pipe_a, x_eval)
    raw_b = score_raw_anomaly(pipe_b, x_eval)

    np.testing.assert_allclose(raw_a, raw_b, rtol=0.0, atol=0.0)

    # Normalizer and feature reference stats must also be completely invariant to fraud outliers.
    norm_a = fit_anomaly_normalizer(score_raw_anomaly(pipe_a, x_a))
    norm_b = fit_anomaly_normalizer(score_raw_anomaly(pipe_b, x_b))
    assert norm_a == norm_b

    ref_a = fit_feature_reference_stats(x_a)
    ref_b = fit_feature_reference_stats(x_b)
    assert ref_a == ref_b


def test_isolation_forest_and_scoring_are_deterministic() -> None:
    df = _make_synthetic_dataset(140, seed=11)
    split = split_chronologically(df, group_boundary_timestamps=True)
    x_legit, _, _ = extract_legitimate_training_features(split.train)
    x_val, _, val_ids = extract_features_and_metadata(split.validation)

    pipe_a = build_isolation_forest_pipeline(n_estimators=60, random_state=42, n_jobs=1)
    pipe_b = build_isolation_forest_pipeline(n_estimators=60, random_state=42, n_jobs=1)
    pipe_a.fit(x_legit)
    pipe_b.fit(x_legit)

    raw_a = score_raw_anomaly(pipe_a, x_val)
    raw_b = score_raw_anomaly(pipe_b, x_val)
    np.testing.assert_array_equal(raw_a, raw_b)

    norm_a = fit_anomaly_normalizer(score_raw_anomaly(pipe_a, x_legit))
    norm_b = fit_anomaly_normalizer(score_raw_anomaly(pipe_b, x_legit))
    assert norm_a == norm_b
    ref_stats = fit_feature_reference_stats(x_legit)

    rf_scores = np.linspace(0.0, 0.9, num=len(x_val))
    frame_a = score_transactions_with_risk_engine(
        x_val,
        val_ids,
        rf_scores,
        raw_a,
        normalizer=norm_a,
        feature_stats=ref_stats,
        rf_threshold=0.30,
    )
    frame_b = score_transactions_with_risk_engine(
        x_val,
        val_ids,
        rf_scores,
        raw_b,
        normalizer=norm_b,
        feature_stats=ref_stats,
        rf_threshold=0.30,
    )
    pd.testing.assert_frame_equal(frame_a, frame_b)


def test_normalization_bounds_monotonicity_and_validation() -> None:
    # Supervised RF [0, 1] -> [0, 100] linear rescaling
    raw_rf = np.array([0.0, 0.15, 0.30, 0.50, 1.0])
    sup = normalize_supervised_scores(raw_rf)
    np.testing.assert_allclose(sup, [0.0, 15.0, 30.0, 50.0, 100.0])

    for bad_rf in (
        np.array([-0.01, 0.5]),
        np.array([0.5, 1.01]),
        np.array([np.nan, 0.2]),
        np.array([np.inf, 0.2]),
        np.array([], dtype=float),
        np.array([True, False]),
        np.array([[0.1, 0.2]]),
    ):
        with pytest.raises(ValueError):
            normalize_supervised_scores(bad_rf)

    # Anomaly percentile min-max scaling clipped strictly to [0, 100]
    ref_raw = np.linspace(0.30, 0.70, num=101)
    normalizer = fit_anomaly_normalizer(
        ref_raw,
        low_percentile=DEFAULT_ANOMALY_LOW_PERCENTILE,
        high_percentile=DEFAULT_ANOMALY_HIGH_PERCENTILE,
    )
    assert normalizer.reference_population == "train_legitimate_only"
    assert normalizer.raw_low < normalizer.raw_high
    assert normalizer.reference_sample_count == 101

    probe = np.array([0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 1.2])
    normed = normalize_anomaly_scores(probe, normalizer)
    assert np.all(normed >= 0.0) and np.all(normed <= 100.0)
    assert normed[0] == 0.0
    assert normed[-1] == 100.0
    assert np.all(np.diff(normed) >= 0.0)

    # Reject degenerate constant distribution
    with pytest.raises(ValueError, match="spread"):
        fit_anomaly_normalizer(np.full(50, 0.5))

    # Reject invalid percentiles
    for low_p, high_p in ((0.0, 99.0), (1.0, 100.0), (50.0, 50.0), (80.0, 20.0), (-1.0, 99.0)):
        with pytest.raises(ValueError):
            fit_anomaly_normalizer(ref_raw, low_percentile=low_p, high_percentile=high_p)
    with pytest.raises(ValueError):
        fit_anomaly_normalizer(ref_raw, low_percentile=True, high_percentile=99.0)  # type: ignore[arg-type]

    # Reject invalid raw anomaly arrays
    for bad_anom in (
        np.array([np.nan, 0.5]),
        np.array([0.5, -np.inf]),
        np.array([], dtype=float),
        np.array(["0.4", "0.5"]),
        np.array([[0.4, 0.5]]),
    ):
        with pytest.raises(ValueError):
            normalize_anomaly_scores(bad_anom, normalizer)


def test_combined_score_weights_and_risk_bands() -> None:
    weights = RiskWeights()
    assert weights.supervised_weight == DEFAULT_SUPERVISED_WEIGHT == 0.70
    assert weights.anomaly_weight == DEFAULT_ANOMALY_WEIGHT == 0.30

    sup = np.array([0.0, 30.0, 60.0, 100.0])
    anom = np.array([0.0, 50.0, 60.0, 100.0])
    combined = compute_combined_risk_score(sup, anom, weights=weights)
    np.testing.assert_allclose(combined, [0.0, 36.0, 60.0, 100.0])

    custom = RiskWeights(supervised_weight=0.50, anomaly_weight=0.50)
    np.testing.assert_allclose(
        compute_combined_risk_score(np.array([20.0]), np.array([80.0]), weights=custom),
        [50.0],
    )

    for bad_w in (
        (0.60, 0.60),
        (0.80, 0.10),
        (-0.10, 1.10),
        (math.nan, 0.5),
        (True, 0.0),
    ):
        with pytest.raises(ValueError):
            RiskWeights(supervised_weight=bad_w[0], anomaly_weight=bad_w[1])  # type: ignore[arg-type]

    bands = RiskBandConfig()
    assert bands.medium_threshold == DEFAULT_MEDIUM_BAND_THRESHOLD
    assert bands.high_threshold == DEFAULT_HIGH_BAND_THRESHOLD
    assert assign_risk_band(0.0, bands) == "Low"
    assert assign_risk_band(29.9999, bands) == "Low"
    assert assign_risk_band(30.0, bands) == "Medium"
    assert assign_risk_band(59.9999, bands) == "Medium"
    assert assign_risk_band(60.0, bands) == "High"
    assert assign_risk_band(100.0, bands) == "High"

    for bad_band in (
        (0.0, 60.0),
        (30.0, 100.0),
        (60.0, 60.0),
        (70.0, 40.0),
        (math.nan, 60.0),
        (True, 60.0),
    ):
        with pytest.raises(ValueError):
            RiskBandConfig(medium_threshold=bad_band[0], high_threshold=bad_band[1])  # type: ignore[arg-type]

    # Ensure human-review recommendations do not promise automatic payment actions.
    for band in ("Low", "Medium", "High"):
        rec = get_human_review_recommendation(band)
        assert isinstance(rec, str) and len(rec) > 10
        lowered = rec.lower()
        assert "automatically block" not in lowered
        assert "auto-approved" not in lowered
        assert "auto-declined" not in lowered
        assert "automatically approve" not in lowered
        assert "automatically decline" not in lowered


def test_reason_codes_are_feature_grounded_and_avoid_pca_semantics() -> None:
    df = _make_synthetic_dataset(100, seed=3)
    x_legit, _, _ = extract_legitimate_training_features(df)
    ref_stats = fit_feature_reference_stats(x_legit)

    # Case 1: High supervised + high anomaly + extreme Amount + extreme V14
    extreme_row = x_legit.iloc[0].copy()
    extreme_row["Amount"] = float(ref_stats.amount_p99) + 500.0
    extreme_row["V14"] = float(ref_stats.pca_mean["V14"]) - 8.0 * float(ref_stats.pca_std["V14"])
    codes_high = generate_reason_codes(
        extreme_row,
        raw_rf_score=0.85,
        supervised_score=85.0,
        anomaly_score=95.0,
        rf_threshold=0.30,
        feature_stats=ref_stats,
    )
    code_names_high = [c["code"] for c in codes_high]
    assert "SUPERVISED_HIGH_SCORE" in code_names_high
    assert "ANOMALY_HIGH_SCORE" in code_names_high
    assert "AMOUNT_HIGH_TAIL" in code_names_high
    assert "PCA_OUTLIER_COMPONENTS" in code_names_high

    for item in codes_high:
        text = item["summary"].lower()
        for forbidden in FORBIDDEN_PCA_SEMANTIC_TERMS:
            assert forbidden not in text, f"Forbidden PCA term '{forbidden}' in: {text}"
        assert "probability" not in text

    # Case 2: Anomaly-only disagreement + zero amount
    zero_amt_row = x_legit.iloc[1].copy()
    zero_amt_row["Amount"] = 0.0
    codes_anom = generate_reason_codes(
        zero_amt_row,
        raw_rf_score=0.05,
        supervised_score=5.0,
        anomaly_score=88.0,
        rf_threshold=0.30,
        feature_stats=ref_stats,
    )
    code_names_anom = [c["code"] for c in codes_anom]
    assert "SIGNAL_DISAGREEMENT_ANOMALY_ONLY" in code_names_anom
    assert "AMOUNT_ZERO" in code_names_anom

    # Case 3: Supervised-only disagreement
    normal_row = x_legit.iloc[2].copy()
    for col in ULB_PCA_COLUMNS:
        normal_row[col] = ref_stats.pca_mean[col]
    normal_row["Amount"] = ref_stats.amount_median
    codes_sup_only = generate_reason_codes(
        normal_row,
        raw_rf_score=0.45,
        supervised_score=45.0,
        anomaly_score=20.0,
        rf_threshold=0.30,
        feature_stats=ref_stats,
    )
    code_names_sup_only = [c["code"] for c in codes_sup_only]
    assert "SUPERVISED_ABOVE_THRESHOLD" in code_names_sup_only
    assert "SIGNAL_DISAGREEMENT_SUPERVISED_ONLY" in code_names_sup_only

    # Case 4: Baseline fallback when nothing is elevated
    codes_low = generate_reason_codes(
        normal_row,
        raw_rf_score=0.01,
        supervised_score=1.0,
        anomaly_score=15.0,
        rf_threshold=0.30,
        feature_stats=ref_stats,
    )
    assert [c["code"] for c in codes_low] == ["BASELINE_NO_ELEVATED_SIGNALS"]


def test_risk_artifact_roundtrip_and_strict_validation(tmp_path: Path) -> None:
    df = _make_synthetic_dataset(140, seed=19)
    split = split_chronologically(df, group_boundary_timestamps=True)
    day3_path = _train_synthetic_day3_rf_artifact(df, tmp_path / "models" / "rf.joblib")

    x_legit, _, _ = extract_legitimate_training_features(split.train)
    iso_pipe = build_isolation_forest_pipeline(n_estimators=40, random_state=42, n_jobs=1)
    iso_pipe.fit(x_legit)
    normalizer = fit_anomaly_normalizer(score_raw_anomaly(iso_pipe, x_legit))
    feature_stats = fit_feature_reference_stats(x_legit)
    weights = RiskWeights()
    bands = RiskBandConfig()

    metadata = {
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
        "risk_weights": weights.to_dict(),
        "risk_bands": bands.to_dict(),
    }

    risk_path = tmp_path / "models" / "risk.joblib"
    manifest_path = tmp_path / "models" / "risk_manifest.json"
    save_risk_artifact(iso_pipe, metadata, risk_path, manifest_path=manifest_path)

    loaded_risk = load_risk_artifact(risk_path)
    assert loaded_risk["metadata"]["is_calibrated_probability"] is False
    assert manifest_path.exists()

    loaded_rf = load_model_artifact(day3_path)
    scored_1 = score_with_risk_artifacts(loaded_rf, loaded_risk, split.validation)
    scored_2 = score_with_risk_artifacts(loaded_rf, loaded_risk, split.validation)
    pd.testing.assert_frame_equal(scored_1, scored_2)
    assert list(scored_1["original_row_id"]) == list(split.validation.index)
    assert (scored_1["is_calibrated_probability"] == False).all()  # noqa: E712
    assert set(scored_1["risk_band"]).issubset({"Low", "Medium", "High"})
    assert scored_1["supervised_score"].between(0.0, 100.0).all()
    assert scored_1["anomaly_score"].between(0.0, 100.0).all()
    assert scored_1["risk_score"].between(0.0, 100.0).all()

    # Invalid artifact structures must be rejected cleanly.
    bad_path = tmp_path / "models" / "bad.joblib"
    joblib.dump(["not", "a", "dict"], bad_path)
    with pytest.raises(ValueError, match="dictionary"):
        load_risk_artifact(bad_path)

    joblib.dump({"metadata": metadata}, bad_path)
    with pytest.raises(ValueError, match="missing required"):
        load_risk_artifact(bad_path)

    joblib.dump({"pipeline": iso_pipe}, bad_path)
    with pytest.raises(ValueError, match="missing required"):
        load_risk_artifact(bad_path)

    unfitted_pipe = Pipeline([("isolation_forest", IsolationForest(random_state=42))])
    with pytest.raises(ValueError, match="not fitted"):
        save_risk_artifact(unfitted_pipe, metadata, tmp_path / "models" / "unfitted.joblib")

    bad_meta = dict(metadata)
    bad_meta["is_calibrated_probability"] = True
    with pytest.raises(ValueError, match="is_calibrated_probability"):
        save_risk_artifact(iso_pipe, bad_meta, tmp_path / "models" / "bad_meta.joblib")

    bad_meta_feat = dict(metadata)
    bad_meta_feat["feature_names"] = [*list(ULB_FEATURE_COLUMNS), "Class"]
    bad_meta_feat["feature_order"] = [*list(ULB_FEATURE_COLUMNS), "Class"]
    with pytest.raises(ValueError, match="forbidden"):
        save_risk_artifact(iso_pipe, bad_meta_feat, tmp_path / "models" / "bad_feat.joblib")


def test_run_day4_pipeline_end_to_end_preserves_day3_artifact(tmp_path: Path) -> None:
    df = _make_synthetic_dataset(200, seed=29)
    csv_path = tmp_path / "data" / "synthetic_ulb.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    rf_artifact = _train_synthetic_day3_rf_artifact(
        df,
        models_dir / "supervised_v1.0.0_random_forest_original.joblib",
        selected_threshold=0.30,
    )
    rf_bytes_before = rf_artifact.read_bytes()

    result = run_day4_pipeline(
        dataset_path=csv_path,
        supervised_artifact_path=rf_artifact,
        models_dir=models_dir,
        reports_dir=reports_dir,
        display_path="synthetic_ulb.csv",
        n_estimators=40,
        max_samples=64,
        n_jobs=1,
    )

    # Day 3 artifact must remain untouched byte-for-byte.
    assert rf_artifact.read_bytes() == rf_bytes_before
    assert result.artifact_path.exists()
    assert result.manifest_path.exists()
    assert result.anomaly_report_path.exists()
    assert result.risk_engine_report_path.exists()

    # Strict JSON validation (reject NaN/Infinity).
    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {token}")

    anomaly_report = json.loads(
        result.anomaly_report_path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
    )
    risk_report = json.loads(
        result.risk_engine_report_path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
    )

    assert anomaly_report["training_population"] == "train_legitimate_only"
    assert anomaly_report["leakage_checks"]["fraud_rows_excluded_from_fit"] is True
    assert anomaly_report["leakage_checks"]["normalizer_fit_on_train_legitimate_only"] is True
    assert anomaly_report["leakage_checks"]["test_used_for_fit_or_normalization"] is False
    assert risk_report["is_calibrated_probability"] is False
    assert risk_report["risk_weights"]["supervised_weight"] == pytest.approx(0.70)
    assert risk_report["risk_weights"]["anomaly_weight"] == pytest.approx(0.30)
    assert risk_report["leakage_checks"]["test_used_for_tuning_or_selection"] is False
    assert "validation" in risk_report["band_distribution"]
    assert "test" in risk_report["band_distribution"]
    assert (
        sum(risk_report["band_distribution"]["validation"].values())
        == risk_report["split_metadata"]["validation_rows"]
    )
    assert (
        risk_report["validation_evaluation"]["escalation_medium_or_high"]["score_type"]
        == COMPOSITE_SCORE_TYPE
    )
    assert risk_report["validation_evaluation"]["escalation_medium_or_high"]["threshold"] == 30.0
    assert (
        risk_report["test_evaluation_read_only"]["escalation_high_only"]["score_type"]
        == COMPOSITE_SCORE_TYPE
    )
    assert risk_report["test_evaluation_read_only"]["escalation_high_only"]["threshold"] == 60.0
    assert (
        sum(risk_report["band_distribution"]["test"].values())
        == risk_report["split_metadata"]["test_rows"]
    )


def test_review_regression_guards_bool_scores_rounding_direction_and_counts() -> None:
    df = _make_synthetic_dataset(120, seed=31)
    x_legit, legit_ids, _ = extract_legitimate_training_features(df)
    iso_pipe = build_isolation_forest_pipeline(
        n_estimators=50, max_samples=64, random_state=42, n_jobs=1
    )
    iso_pipe.fit(x_legit)

    # 1. Raw anomaly score direction: extreme synthetic outlier scores higher than typical row.
    typical = x_legit.iloc[[0]].copy()
    for col in ULB_PCA_COLUMNS:
        typical[col] = float(x_legit[col].median())
    typical["Amount"] = float(x_legit["Amount"].median())
    outlier = typical.copy()
    outlier["V14"] = -25.0
    outlier["V17"] = -25.0
    outlier["Amount"] = 25_000.0
    raw_pair = score_raw_anomaly(iso_pipe, pd.concat([typical, outlier]))
    assert raw_pair[1] > raw_pair[0]

    raw_legit = score_raw_anomaly(iso_pipe, x_legit)
    normalizer = fit_anomaly_normalizer(raw_legit)
    feature_stats = fit_feature_reference_stats(x_legit)

    # 2. Boolean raw anomaly scores must be rejected before float coercion.
    with pytest.raises(ValueError, match="numeric and non-boolean"):
        score_transactions_with_risk_engine(
            x_legit.iloc[:2],
            legit_ids[:2],
            np.array([0.1, 0.2]),
            np.array([True, False]),
            normalizer=normalizer,
            feature_stats=feature_stats,
            rf_threshold=0.30,
        )

    # 3. Rounded risk score (29.9999997 -> 30.0, 59.9999997 -> 60.0) drives risk_band consistently.
    linear_norm = AnomalyNormalizer(
        method="percentile_min_max_clipped_0_100",
        reference_population="train_legitimate_only",
        low_percentile=1.0,
        high_percentile=99.0,
        raw_low=0.0,
        raw_high=100.0,
        reference_sample_count=100,
        summary_stats={"min": 0.0, "max": 100.0},
    )
    edge_scored = score_transactions_with_risk_engine(
        x_legit.iloc[:2],
        legit_ids[:2],
        np.array([0.0, 0.60]),
        np.array([99.999999, 59.999999]),
        normalizer=linear_norm,
        feature_stats=feature_stats,
        rf_threshold=0.30,
    )
    assert list(edge_scored["risk_score"]) == [30.0, 60.0]
    assert list(edge_scored["risk_band"]) == ["Medium", "High"]
    for score_val, band_val in zip(
        edge_scored["risk_score"], edge_scored["risk_band"], strict=True
    ):
        assert assign_risk_band(float(score_val)) == band_val

    # 4. Boolean (and float) reference_sample_count rejected by from_dict and __post_init__.
    for bad_count in (True, False, 10.5, 0, -5):
        bad_norm = normalizer.to_dict()
        bad_norm["reference_sample_count"] = bad_count
        with pytest.raises(ValueError, match="reference_sample_count"):
            AnomalyNormalizer.from_dict(bad_norm)

        bad_stats = feature_stats.to_dict()
        bad_stats["reference_sample_count"] = bad_count
        with pytest.raises(ValueError, match="reference_sample_count"):
            FeatureReferenceStats.from_dict(bad_stats)
