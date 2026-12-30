"""Unit and leakage-prevention tests for the CreditGuard Day 3 ML pipeline.

All fixtures in this module are tiny synthetic in-memory DataFrames created solely
to test feature extraction, zero-leakage guarantees, duplicate handling, warning
capture, metrics, calibration, artifact round-trips, and pipeline orchestration.
They are NOT real transactions or model-performance evidence.
"""

import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from creditguard.data import ULB_FEATURE_COLUMNS, ULB_PCA_COLUMNS, ULB_REQUIRED_COLUMNS
from creditguard.data.splitter import split_chronologically
from creditguard.ml import (
    DEFAULT_RANDOM_STATE,
    MODEL_VERSION,
    build_logistic_regression_pipeline,
    build_predictions_frame,
    build_random_forest_pipeline,
    compute_binary_metrics,
    compute_calibration_diagnostics,
    deduplicate_training_split,
    extract_features_and_metadata,
    fit_model_with_warning_capture,
    load_model_artifact,
    predict_with_artifact,
    run_day3_pipeline,
    save_model_artifact,
    select_threshold_on_validation,
)


def _make_synthetic_dataset(rows: int = 160, *, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic separable synthetic ULB-shaped DataFrame for tests."""
    rng = np.random.default_rng(seed)
    times = np.arange(rows, dtype=float) * 5.0
    y = np.zeros(rows, dtype=int)
    # Place fraud examples across early, middle, and late time windows.
    fraud_indices = [5, 18, 30, 44, 62, 79, 95, 108, 120, 128, 141, 152]
    for idx in fraud_indices:
        if idx < rows:
            y[idx] = 1

    data: dict[str, np.ndarray] = {"Time": times}
    for col in ULB_PCA_COLUMNS:
        data[col] = rng.normal(0.0, 1.0, size=rows)
    # Add signal on V14/V17/V4 so models learn non-trivial separation on the fixture.
    data["V14"] = data["V14"] - 3.5 * y
    data["V17"] = data["V17"] - 3.0 * y
    data["V4"] = data["V4"] + 2.5 * y
    data["Amount"] = np.round(rng.uniform(1.0, 200.0, size=rows), 2)
    data["Class"] = y
    return pd.DataFrame(data, columns=list(ULB_REQUIRED_COLUMNS))


def test_extract_features_and_metadata_excludes_target_and_row_id() -> None:
    df = _make_synthetic_dataset(30)
    df.index = pd.Index(np.arange(100, 130), name="csv_pos")

    x_df, y_arr, row_ids = extract_features_and_metadata(df)

    assert list(x_df.columns) == list(ULB_FEATURE_COLUMNS)
    assert len(x_df.columns) == 30
    assert "Class" not in x_df.columns
    assert "original_row_id" not in x_df.columns
    assert len(y_arr) == 30
    assert len(row_ids) == 30
    np.testing.assert_array_equal(row_ids, np.arange(100, 130))
    assert set(np.unique(y_arr)).issubset({0, 1})


def test_extract_features_rejects_duplicate_index_and_bad_columns() -> None:
    df = _make_synthetic_dataset(10)
    df.index = pd.Index([0, 0, 2, 3, 4, 5, 6, 7, 8, 9])
    with pytest.raises(ValueError, match="unique"):
        extract_features_and_metadata(df)

    bad_df = _make_synthetic_dataset(10).drop(columns=["V10"])
    with pytest.raises(ValueError, match="Missing required feature"):
        extract_features_and_metadata(bad_df)

    bool_df = _make_synthetic_dataset(10)
    bool_df["Amount"] = bool_df["Amount"] > 50.0
    with pytest.raises(ValueError, match="numeric"):
        extract_features_and_metadata(bool_df)


def test_deduplicate_training_split_never_uses_class_and_reports_conflicts() -> None:
    df = _make_synthetic_dataset(20)
    # Row 20: exact duplicate of row 0 (same features, same Class=0).
    exact_dup = df.iloc[[0]].copy()
    exact_dup.index = pd.Index([100])
    # Row 21: feature duplicate of row 1, conflicting Class label.
    conflict_dup = df.iloc[[1]].copy()
    conflict_dup["Class"] = 1 - int(conflict_dup["Class"].iloc[0])
    conflict_dup.index = pd.Index([101])
    combined = pd.concat([df, exact_dup, conflict_dup])
    combined_before = combined.copy(deep=True)

    dedup_df, summary = deduplicate_training_split(combined)

    # Original frame must not be mutated.
    pd.testing.assert_frame_equal(combined, combined_before)
    assert len(dedup_df) == 20
    # First row retained regardless of Class label.
    assert 0 in dedup_df.index and 100 not in dedup_df.index
    assert 1 in dedup_df.index and 101 not in dedup_df.index
    assert int(dedup_df.loc[1, "Class"]) == int(combined.loc[1, "Class"])

    assert summary["original_row_count"] == 22
    assert summary["deduplicated_row_count"] == 20
    assert summary["removed_duplicate_row_count"] == 2
    assert summary["conflicting_label_group_count"] == 1
    assert summary["conflicting_label_row_count"] == 2
    assert summary["used_class_for_retention"] is False
    assert summary["keep_strategy"] == "first_on_feature_columns_only"

    # Reversing Class values of non-retained duplicates must keep exact same retained row IDs.
    flipped = combined.copy()
    flipped.loc[100, "Class"] = 1
    flipped.loc[101, "Class"] = int(flipped.loc[1, "Class"])
    dedup_flipped, _ = deduplicate_training_split(flipped)
    pd.testing.assert_index_equal(dedup_df.index, dedup_flipped.index)


def test_scaler_is_fitted_strictly_on_training_partition_only() -> None:
    df = _make_synthetic_dataset(100)
    # Inject extreme values in validation & test that would drastically shift scaler stats.
    df.loc[75, "Amount"] = 1_000_000.0
    df.loc[95, "Amount"] = 5_000_000.0
    split = split_chronologically(df)

    x_train, y_train, _ = extract_features_and_metadata(split.train)
    pipeline = build_logistic_regression_pipeline(random_state=DEFAULT_RANDOM_STATE)
    fit_result = fit_model_with_warning_capture(pipeline, x_train, y_train)

    scaler: StandardScaler = fit_result.estimator.named_steps["scaler"]
    amount_idx = list(ULB_FEATURE_COLUMNS).index("Amount")
    expected_mean = float(x_train["Amount"].mean())
    expected_std = float(x_train["Amount"].std(ddof=0))
    assert scaler.mean_[amount_idx] == pytest.approx(expected_mean, rel=1e-9)
    assert scaler.scale_[amount_idx] == pytest.approx(expected_std, rel=1e-9)
    assert scaler.n_samples_seen_ == len(x_train)


def test_fit_model_captures_convergence_warnings() -> None:
    df = _make_synthetic_dataset(80)
    x_df, y_arr, _ = extract_features_and_metadata(df)
    # Deliberately force max_iter=1 so LogisticRegression emits a ConvergenceWarning.
    unconverged = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1, solver="lbfgs", random_state=42)),
        ]
    )
    with warnings.catch_warnings(record=True) as outer:
        warnings.simplefilter("always")
        result = fit_model_with_warning_capture(unconverged, x_df, y_arr)

    assert result.convergence_warning_count >= 1
    assert any(
        "failed to converge" in msg.lower() or "convergence" in msg.lower()
        for msg in result.convergence_warning_messages
    )
    # Verify ConvergenceWarning was captured inside our helper rather than silently lost.
    assert not any(issubclass(w.category, ConvergenceWarning) for w in outer)


def test_random_forest_pipeline_configuration_and_determinism() -> None:
    df = _make_synthetic_dataset(80)
    x_df, y_arr, _ = extract_features_and_metadata(df)
    rf_a = build_random_forest_pipeline(n_estimators=20, max_depth=6, random_state=42, n_jobs=1)
    rf_b = build_random_forest_pipeline(n_estimators=20, max_depth=6, random_state=42, n_jobs=1)
    rf_a.fit(x_df, y_arr)
    rf_b.fit(x_df, y_arr)

    assert rf_a.named_steps["classifier"].class_weight == "balanced_subsample"
    np.testing.assert_allclose(rf_a.predict_proba(x_df)[:, 1], rf_b.predict_proba(x_df)[:, 1])

    lr_a = build_logistic_regression_pipeline(random_state=42)
    lr_b = build_logistic_regression_pipeline(random_state=42)
    lr_a.fit(x_df, y_arr)
    lr_b.fit(x_df, y_arr)
    assert lr_a.named_steps["classifier"].class_weight == "balanced"
    np.testing.assert_allclose(lr_a.predict_proba(x_df)[:, 1], lr_b.predict_proba(x_df)[:, 1])


def test_metrics_threshold_selection_and_calibration_diagnostics() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    y_score = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.55, 0.12, 0.08, 0.70, 0.90])

    metrics = compute_binary_metrics(y_true, y_score, threshold=0.50)
    metrics_repeat = compute_binary_metrics(y_true, y_score, threshold=0.50)
    assert metrics == metrics_repeat
    assert metrics["confusion_matrix"] == {"tn": 7, "fp": 1, "fn": 0, "tp": 2}
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 0
    assert metrics["predicted_positives"] == 3
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1_score"] == pytest.approx(0.8)
    assert metrics["fraud_prevalence"] == pytest.approx(0.2)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)

    selection = select_threshold_on_validation(y_true, y_score)
    selection_repeat = select_threshold_on_validation(y_true, y_score)
    assert selection == selection_repeat
    assert 0.55 < selection["selected_threshold"] <= 0.70 or selection["selected_f1"] >= 0.8
    assert selection["selection_split"] == "validation_only"
    assert len(selection["grid_results"]) > 5

    cal = compute_calibration_diagnostics(y_true, y_score, n_bins=5)
    cal_repeat = compute_calibration_diagnostics(y_true, y_score, n_bins=5)
    assert cal == cal_repeat
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert cal["log_loss"] > 0.0
    assert 0.0 <= cal["expected_calibration_error"] <= 1.0
    assert cal["is_calibrated_probability"] is False
    assert sum(b["count"] for b in cal["reliability_bins"]) == len(y_true)


def test_artifact_save_load_and_schema_validated_prediction(tmp_path: Path) -> None:
    df = _make_synthetic_dataset(80)
    split = split_chronologically(df)
    x_train, y_train, _ = extract_features_and_metadata(split.train)
    fit_result = fit_model_with_warning_capture(
        build_logistic_regression_pipeline(random_state=42),
        x_train,
        y_train,
    )

    artifact_path = tmp_path / "models" / "test_model.joblib"
    metadata = {
        "model_version": MODEL_VERSION,
        "model_key": "logistic_regression",
        "model_name": "Logistic Regression",
        "training_variant": "original",
        "feature_names": list(ULB_FEATURE_COLUMNS),
        "feature_order": list(ULB_FEATURE_COLUMNS),
        "target_column": "Class",
        "metadata_columns": ["original_row_id"],
        "selected_threshold": 0.65,
        "score_type": "uncalibrated_class_weighted_score",
    }
    save_model_artifact(fit_result.estimator, metadata, artifact_path)
    loaded = load_model_artifact(artifact_path)

    assert loaded["metadata"]["model_version"] == MODEL_VERSION
    assert loaded["metadata"]["feature_order"] == list(ULB_FEATURE_COLUMNS)

    preds = predict_with_artifact(loaded, split.test)
    assert list(preds.columns) == ["original_row_id", "raw_score", "flagged", "score_type"]
    np.testing.assert_array_equal(preds["original_row_id"].to_numpy(), split.test.index.to_numpy())
    assert (preds["score_type"] == "uncalibrated_class_weighted_score").all()

    # Exact bit-for-bit equality against direct pipeline scoring.
    x_test, _, _ = extract_features_and_metadata(split.test)
    direct = fit_result.estimator.predict_proba(x_test)[:, 1]
    np.testing.assert_allclose(preds["raw_score"].to_numpy(), direct)

    # Reordered input columns must still score identically when using explicit feature_order.
    reordered = split.test[list(reversed(ULB_FEATURE_COLUMNS))].copy()
    preds_reordered = predict_with_artifact(loaded, reordered)
    np.testing.assert_allclose(preds_reordered["raw_score"].to_numpy(), direct)

    # Missing required feature must fail loudly.
    with pytest.raises(ValueError, match="Missing required feature"):
        predict_with_artifact(loaded, split.test.drop(columns=["V14"]))

    # Prohibited sensitive column must be rejected.
    prohibited = split.test.copy()
    prohibited["pan"] = "4111"
    with pytest.raises(ValueError, match="Prohibited sensitive column"):
        predict_with_artifact(loaded, prohibited)


def test_run_day3_pipeline_end_to_end_on_synthetic_csv(tmp_path: Path) -> None:
    df = _make_synthetic_dataset(180)
    # Add an exact duplicate inside train and a non-time duplicate across train/test.
    dup_in_train = df.iloc[[2]].copy()
    dup_in_train["Time"] = df.iloc[2]["Time"]
    df = pd.concat([df, dup_in_train], ignore_index=True)
    nontime_cols = [*ULB_PCA_COLUMNS, "Amount"]
    df.loc[170, nontime_cols] = df.loc[3, nontime_cols]
    df.loc[170, "Class"] = 0

    csv_path = tmp_path / "synthetic_creditcard.csv"
    df.to_csv(csv_path, index=False)
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    result = run_day3_pipeline(
        dataset_path=csv_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        display_path="synthetic_creditcard.csv",
        rf_n_estimators=20,
        rf_max_depth=6,
        rf_n_jobs=1,
    )

    assert result.artifact_path.exists()
    assert result.manifest_path.exists()
    for report_path in (
        result.comparison_report_path,
        result.evaluation_report_path,
        result.duplicate_report_path,
    ):
        assert report_path.exists()
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        assert payload  # non-empty valid JSON

    comparison = json.loads(result.comparison_report_path.read_text(encoding="utf-8"))
    assert len(comparison["candidates"]) == 4
    assert comparison["selection_basis"] == "validation_only"
    assert comparison["test_used_for_selection"] is False

    eval_summary = json.loads(result.evaluation_report_path.read_text(encoding="utf-8"))
    leakage = eval_summary["leakage_checks"]
    assert leakage["class_excluded_from_features"] is True
    assert leakage["original_row_id_excluded_from_features"] is True
    assert leakage["train_val_row_id_disjoint"] is True
    assert leakage["train_test_row_id_disjoint"] is True
    assert leakage["val_test_row_id_disjoint"] is True
    assert leakage["test_used_for_selection_or_tuning"] is False
    assert eval_summary["selected_model"]["calibration"]["is_calibrated_probability"] is False
    assert eval_summary["test_evaluation"]["row_count"] == len(
        split_chronologically(df).test
    )
    assert eval_summary["test_evaluation"]["original_row_id_count"] == (
        eval_summary["test_evaluation"]["row_count"]
    )
    assert "non_time_duplicate_diagnostic" in eval_summary

    dup_report = json.loads(result.duplicate_report_path.read_text(encoding="utf-8"))
    assert dup_report["training_deduplication"]["removed_duplicate_row_count"] >= 1
    assert dup_report["training_deduplication"]["used_class_for_retention"] is False


def _valid_artifact_metadata() -> dict[str, object]:
    """Return a valid metadata dict matching saved Day 3 artifact schema."""
    return {
        "model_version": MODEL_VERSION,
        "model_key": "logistic_regression",
        "model_name": "Logistic Regression",
        "training_variant": "original",
        "feature_names": list(ULB_FEATURE_COLUMNS),
        "feature_order": list(ULB_FEATURE_COLUMNS),
        "target_column": "Class",
        "metadata_columns": ["original_row_id"],
        "selected_threshold": 0.65,
        "score_type": "uncalibrated_class_weighted_score",
    }


def _fit_tiny_lr_pipeline() -> tuple[Pipeline, pd.DataFrame]:
    """Fit a small deterministic LR pipeline on synthetic data for artifact tests."""
    df = _make_synthetic_dataset(80)
    split = split_chronologically(df)
    x_train, y_train, _ = extract_features_and_metadata(split.train)
    fit_result = fit_model_with_warning_capture(
        build_logistic_regression_pipeline(random_state=42),
        x_train,
        y_train,
    )
    return fit_result.estimator, split.test


class _BadScoreClassifier(BaseEstimator, ClassifierMixin):
    """Test double that returns arbitrary caller-provided scores from predict_proba."""

    def __init__(self, bad_value: float = math.nan) -> None:
        self.bad_value = bad_value
        self.classes_ = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_BadScoreClassifier":
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        col1 = np.full(len(X), self.bad_value, dtype=np.float64)
        return np.column_stack([1.0 - col1, col1])


@pytest.mark.parametrize(
    ("bad_payload", "match"),
    [
        ("not-a-dict", "expected a dictionary"),
        (["pipeline", "metadata"], "expected a dictionary"),
        ({}, "missing required key"),
        ({"pipeline": "missing-meta"}, "metadata"),
        ({"metadata": _valid_artifact_metadata()}, "pipeline"),
    ],
)
def test_load_model_artifact_rejects_invalid_structures(
    tmp_path: Path,
    bad_payload: object,
    match: str,
) -> None:
    artifact_path = tmp_path / "bad_structure.joblib"
    joblib.dump(bad_payload, artifact_path)
    with pytest.raises(ValueError, match=match):
        load_model_artifact(artifact_path)


def test_load_model_artifact_rejects_non_dict_and_missing_metadata(tmp_path: Path) -> None:
    pipeline, _ = _fit_tiny_lr_pipeline()

    non_dict_path = tmp_path / "non_dict_meta.joblib"
    joblib.dump({"pipeline": pipeline, "metadata": ["not", "a", "dict"]}, non_dict_path)
    with pytest.raises(ValueError, match="dictionary"):
        load_model_artifact(non_dict_path)

    missing_key_meta = _valid_artifact_metadata()
    del missing_key_meta["score_type"]
    missing_key_path = tmp_path / "missing_key.joblib"
    joblib.dump({"pipeline": pipeline, "metadata": missing_key_meta}, missing_key_path)
    with pytest.raises(ValueError, match="missing required key"):
        load_model_artifact(missing_key_path)


@pytest.mark.parametrize(
    ("bad_names", "bad_order", "match"),
    [
        (list(ULB_FEATURE_COLUMNS), list(reversed(ULB_FEATURE_COLUMNS)), "match exactly"),
        ("Time,V1", "Time,V1", "non-empty list or tuple"),
        ([], [], "non-empty list or tuple"),
        (["Time", "Time"], ["Time", "Time"], "duplicate feature names"),
        (["Time", "Class"], ["Time", "Class"], "forbidden"),
        (["Time", "original_row_id"], ["Time", "original_row_id"], "forbidden"),
        (["Time", 123], ["Time", 123], "non-empty strings"),
    ],
)
def test_load_model_artifact_rejects_invalid_feature_schema(
    tmp_path: Path,
    bad_names: object,
    bad_order: object,
    match: str,
) -> None:
    pipeline, _ = _fit_tiny_lr_pipeline()
    metadata = _valid_artifact_metadata()
    metadata["feature_names"] = bad_names
    metadata["feature_order"] = bad_order
    artifact_path = tmp_path / "bad_features.joblib"
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, artifact_path)
    with pytest.raises(ValueError, match=match):
        load_model_artifact(artifact_path)


@pytest.mark.parametrize(
    "bad_threshold",
    [0, 0.0, 1, 1.0, -0.25, 1.5, math.nan, math.inf, -math.inf, True, "0.5", None],
)
def test_load_model_artifact_rejects_invalid_threshold_metadata(
    tmp_path: Path,
    bad_threshold: object,
) -> None:
    pipeline, _ = _fit_tiny_lr_pipeline()
    metadata = _valid_artifact_metadata()
    metadata["selected_threshold"] = bad_threshold
    artifact_path = tmp_path / "bad_threshold.joblib"
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, artifact_path)
    with pytest.raises(ValueError, match="Threshold|numeric"):
        load_model_artifact(artifact_path)


def test_load_model_artifact_rejects_invalid_score_type_and_pipeline(tmp_path: Path) -> None:
    pipeline, _ = _fit_tiny_lr_pipeline()
    bad_score_meta = _valid_artifact_metadata()
    bad_score_meta["score_type"] = "calibrated_probability"
    bad_score_path = tmp_path / "bad_score_type.joblib"
    joblib.dump({"pipeline": pipeline, "metadata": bad_score_meta}, bad_score_path)
    with pytest.raises(ValueError, match="score_type"):
        load_model_artifact(bad_score_path)

    non_pipeline_path = tmp_path / "non_pipeline.joblib"
    joblib.dump(
        {"pipeline": object(), "metadata": _valid_artifact_metadata()},
        non_pipeline_path,
    )
    with pytest.raises(ValueError, match="Pipeline"):
        load_model_artifact(non_pipeline_path)

    unfitted_rf_path = tmp_path / "unfitted_rf.joblib"
    joblib.dump(
        {"pipeline": build_random_forest_pipeline(n_estimators=5),
         "metadata": _valid_artifact_metadata()},
        unfitted_rf_path,
    )
    with pytest.raises(ValueError, match="not fitted"):
        load_model_artifact(unfitted_rf_path)

    # Fitted classifier paired with unfitted scaler must also be rejected.
    fitted_clf = pipeline.named_steps["classifier"]
    mixed_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", fitted_clf)])
    mixed_path = tmp_path / "unfitted_scaler.joblib"
    joblib.dump(
        {"pipeline": mixed_pipeline, "metadata": _valid_artifact_metadata()},
        mixed_path,
    )
    with pytest.raises(ValueError, match="not fitted"):
        load_model_artifact(mixed_path)


def test_predict_with_artifact_default_and_custom_thresholds() -> None:
    pipeline, test_df = _fit_tiny_lr_pipeline()
    artifact = {"pipeline": pipeline, "metadata": _valid_artifact_metadata()}

    preds_default = predict_with_artifact(artifact, test_df)
    expected_default = preds_default["raw_score"] >= 0.65
    pd.testing.assert_series_equal(preds_default["flagged"], expected_default, check_names=False)
    np.testing.assert_array_equal(
        preds_default["original_row_id"].to_numpy(), test_df.index.to_numpy()
    )

    preds_custom = predict_with_artifact(artifact, test_df, threshold=0.20)
    expected_custom = preds_custom["raw_score"] >= 0.20
    pd.testing.assert_series_equal(preds_custom["flagged"], expected_custom, check_names=False)


@pytest.mark.parametrize(
    "bad_threshold",
    [0, 0.0, 1, 1.0, -0.01, 1.01, math.nan, math.inf, -math.inf, True],
)
def test_inference_rejects_invalid_thresholds(bad_threshold: object) -> None:
    pipeline, test_df = _fit_tiny_lr_pipeline()
    artifact = {"pipeline": pipeline, "metadata": _valid_artifact_metadata()}

    with pytest.raises(ValueError, match="Threshold"):
        predict_with_artifact(artifact, test_df, threshold=bad_threshold)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Threshold"):
        build_predictions_frame(
            np.array([0, 1]),
            np.array([0.2, 0.8]),
            threshold=bad_threshold,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, -0.01, 1.01])
def test_inference_rejects_non_finite_and_out_of_range_scores(bad_score: float) -> None:
    with pytest.raises(ValueError, match="NaN|infinite|\\[0, 1\\]"):
        build_predictions_frame(
            np.array([0, 1]),
            np.array([0.2, bad_score]),
            threshold=0.5,
        )

    # Also verify predict_with_artifact rejects bad scores emitted by a pipeline.
    df = _make_synthetic_dataset(10)
    fake_clf = _BadScoreClassifier(bad_value=bad_score).fit(
        df[list(ULB_FEATURE_COLUMNS)],
        df["Class"],
    )
    fake_pipeline = Pipeline([("classifier", fake_clf)])
    artifact = {"pipeline": fake_pipeline, "metadata": _valid_artifact_metadata()}
    with pytest.raises(ValueError, match="NaN|infinite|\\[0, 1\\]"):
        predict_with_artifact(artifact, df)


def test_build_predictions_frame_rejects_length_mismatch_and_bad_score_type() -> None:
    with pytest.raises(ValueError, match="equal length"):
        build_predictions_frame(np.array([0]), np.array([0.2, 0.8]), threshold=0.5)
    with pytest.raises(ValueError, match="score_type"):
        build_predictions_frame(
            np.array([0, 1]),
            np.array([0.2, 0.8]),
            threshold=0.5,
            score_type="fraud_probability",
        )
