"""End-to-end Day 3 supervised training, duplicate benchmark, and evaluation pipeline."""

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from creditguard.data.splitter import (
    build_split_summary,
    split_chronologically,
    verify_chronological_split,
)
from creditguard.data.ulb_loader import (
    ULB_FEATURE_COLUMNS,
    ULB_TARGET_COLUMN,
    compute_file_provenance,
    load_ulb_dataset,
)
from creditguard.ml.artifacts import MODEL_VERSION, save_model_artifact
from creditguard.ml.evaluation import (
    SCORE_TYPE_UNCALIBRATED,
    compute_binary_metrics,
    compute_calibration_diagnostics,
    compute_non_time_duplicate_diagnostic_slice,
    select_threshold_on_validation,
)
from creditguard.ml.features import (
    ORIGINAL_ROW_ID_COLUMN,
    deduplicate_training_split,
    extract_features_and_metadata,
)
from creditguard.ml.models import (
    DEFAULT_LR_C,
    DEFAULT_LR_MAX_ITER,
    DEFAULT_LR_SOLVER,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RF_MAX_DEPTH,
    DEFAULT_RF_MIN_SAMPLES_LEAF,
    DEFAULT_RF_N_ESTIMATORS,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    describe_pipeline_config,
    fit_model_with_warning_capture,
)

DEFAULT_REFERENCE_THRESHOLD = 0.50


@dataclass(frozen=True)
class Day3PipelineResult:
    """Paths and key summaries returned by run_day3_pipeline."""

    artifact_path: Path
    manifest_path: Path
    comparison_report_path: Path
    evaluation_report_path: Path
    duplicate_report_path: Path
    selected_model_key: str
    selected_training_variant: str
    selected_threshold: float
    validation_summary: dict[str, Any]
    test_summary: dict[str, Any]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write strictly valid JSON (allow_nan=False) with deterministic formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _row_id_fingerprint(row_ids: np.ndarray) -> str:
    """Compute SHA-256 fingerprint of ordered original_row_id values."""
    hasher = hashlib.sha256()
    for row_id in row_ids:
        hasher.update(f"{int(row_id)}\n".encode())
    return hasher.hexdigest()


def _train_and_score_candidate(
    *,
    model_key: str,
    model_name: str,
    training_variant: str,
    pipeline: Any,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[dict[str, Any], Any, np.ndarray]:
    """Fit one candidate on training data and evaluate strictly on validation data."""
    fit_result = fit_model_with_warning_capture(pipeline, x_train, y_train)
    val_scores = fit_result.estimator.predict_proba(x_val)[:, 1]

    ref_metrics = compute_binary_metrics(y_val, val_scores, threshold=DEFAULT_REFERENCE_THRESHOLD)
    threshold_sel = select_threshold_on_validation(y_val, val_scores)
    tuned_metrics = compute_binary_metrics(
        y_val,
        val_scores,
        threshold=threshold_sel["selected_threshold"],
    )
    calibration = compute_calibration_diagnostics(y_val, val_scores)

    record: dict[str, Any] = {
        "model_key": model_key,
        "model_name": model_name,
        "training_variant": training_variant,
        "train_row_count": int(len(x_train)),
        "train_fraud_count": int((y_train == 1).sum()),
        "fit_duration_seconds": fit_result.fit_duration_seconds,
        "n_iter": fit_result.n_iter,
        "convergence_warning_count": fit_result.convergence_warning_count,
        "convergence_warning_messages": list(fit_result.convergence_warning_messages),
        "other_warning_count": fit_result.other_warning_count,
        "other_warning_messages": list(fit_result.other_warning_messages),
        "model_config": describe_pipeline_config(fit_result.estimator),
        "validation_metrics_at_0_50": ref_metrics,
        "validation_threshold_selection": threshold_sel,
        "validation_metrics_at_selected_threshold": tuned_metrics,
        "calibration": calibration,
    }
    return record, fit_result.estimator, val_scores


def _select_winner(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select winning (model, training_variant) strictly on validation metrics.

    Priority:
    1. Higher validation Average Precision (PR-AUC)
    2. Higher validation F1-score at validation-selected threshold
    3. Lower validation false positives
    4. Prefer original training split (approved primary baseline) on exact tie
    """
    return max(
        candidates,
        key=lambda rec: (
            rec["validation_metrics_at_selected_threshold"]["average_precision"],
            rec["validation_metrics_at_selected_threshold"]["f1_score"],
            -rec["validation_metrics_at_selected_threshold"]["false_positives"],
            1 if rec["training_variant"] == "original" else 0,
        ),
    )


def _variant_comparison_delta(
    candidates: list[dict[str, Any]],
    model_key: str,
) -> dict[str, Any]:
    """Compute validation delta (deduplicated minus original) for one model family."""
    orig = next(
        c for c in candidates if c["model_key"] == model_key and c["training_variant"] == "original"
    )
    dedup = next(
        c
        for c in candidates
        if c["model_key"] == model_key and c["training_variant"] == "deduplicated"
    )
    m_orig = orig["validation_metrics_at_selected_threshold"]
    m_dedup = dedup["validation_metrics_at_selected_threshold"]
    return {
        "model_key": model_key,
        "original_validation_ap": m_orig["average_precision"],
        "deduplicated_validation_ap": m_dedup["average_precision"],
        "delta_ap_dedup_minus_orig": round(
            m_dedup["average_precision"] - m_orig["average_precision"], 6
        ),
        "original_validation_f1": m_orig["f1_score"],
        "deduplicated_validation_f1": m_dedup["f1_score"],
        "delta_f1_dedup_minus_orig": round(m_dedup["f1_score"] - m_orig["f1_score"], 6),
        "original_validation_roc_auc": m_orig["roc_auc"],
        "deduplicated_validation_roc_auc": m_dedup["roc_auc"],
        "delta_roc_auc_dedup_minus_orig": round(m_dedup["roc_auc"] - m_orig["roc_auc"], 6),
        "original_validation_fp": m_orig["false_positives"],
        "deduplicated_validation_fp": m_dedup["false_positives"],
        "original_validation_fn": m_orig["false_negatives"],
        "deduplicated_validation_fn": m_dedup["false_negatives"],
    }


def _build_environment_info() -> dict[str, str]:
    """Capture runtime library versions for reproducibility."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def run_day3_pipeline(
    dataset_path: Path | str,
    models_dir: Path | str,
    reports_dir: Path | str,
    *,
    display_path: str = "data/raw/creditcard.csv",
    random_state: int = DEFAULT_RANDOM_STATE,
    lr_max_iter: int = DEFAULT_LR_MAX_ITER,
    lr_solver: str = DEFAULT_LR_SOLVER,
    lr_c: float = DEFAULT_LR_C,
    rf_n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    rf_max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    rf_min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
    rf_n_jobs: int = -1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Day3PipelineResult:
    """Execute the full Day 3 supervised classification workflow with zero leakage."""
    dataset_file = Path(dataset_path)
    provenance = compute_file_provenance(dataset_file, display_path=display_path)
    df, quality_report = load_ulb_dataset(dataset_file, strict_quality=True)

    # Reuse Day 2 Alt A chronological split (grouped boundary timestamps).
    split = split_chronologically(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        group_boundary_timestamps=True,
    )
    verification = verify_chronological_split(split, df)
    if not verification["all_checks_passed"]:
        raise RuntimeError(f"Chronological split verification failed: {verification}")

    split_summary = build_split_summary(split, df)

    # Strict feature/target/metadata separation.
    x_train_orig, y_train_orig, train_orig_row_ids = extract_features_and_metadata(split.train)
    train_dedup_df, dedup_summary = deduplicate_training_split(split.train)
    x_train_dedup, y_train_dedup, train_dedup_row_ids = extract_features_and_metadata(
        train_dedup_df
    )
    x_val, y_val, val_row_ids = extract_features_and_metadata(split.validation)
    x_test, y_test, test_row_ids = extract_features_and_metadata(split.test)

    # Verify disjoint original_row_id sets across partitions.
    assert set(train_orig_row_ids).isdisjoint(set(val_row_ids))
    assert set(train_orig_row_ids).isdisjoint(set(test_row_ids))
    assert set(val_row_ids).isdisjoint(set(test_row_ids))
    assert set(train_dedup_row_ids).issubset(set(train_orig_row_ids))

    model_specs = (
        (
            "logistic_regression",
            "Logistic Regression (StandardScaler + balanced)",
            lambda: build_logistic_regression_pipeline(
                random_state=random_state,
                max_iter=lr_max_iter,
                solver=lr_solver,
                c_value=lr_c,
            ),
        ),
        (
            "random_forest",
            "Random Forest (balanced_subsample)",
            lambda: build_random_forest_pipeline(
                n_estimators=rf_n_estimators,
                max_depth=rf_max_depth,
                min_samples_leaf=rf_min_samples_leaf,
                random_state=random_state,
                n_jobs=rf_n_jobs,
            ),
        ),
    )

    variant_data = (
        ("original", x_train_orig, y_train_orig),
        ("deduplicated", x_train_dedup, y_train_dedup),
    )

    candidates: list[dict[str, Any]] = []
    fitted_estimators: dict[tuple[str, str], Any] = {}

    # Phase 1: Train all 4 candidates and evaluate strictly on validation.
    for variant_name, x_tr, y_tr in variant_data:
        for model_key, model_name, builder in model_specs:
            record, estimator, _ = _train_and_score_candidate(
                model_key=model_key,
                model_name=model_name,
                training_variant=variant_name,
                pipeline=builder(),
                x_train=x_tr,
                y_train=y_tr,
                x_val=x_val,
                y_val=y_val,
            )
            candidates.append(record)
            fitted_estimators[(model_key, variant_name)] = estimator

    # Phase 2: Select winning model, training variant, and threshold on validation ONLY.
    winner = _select_winner(candidates)
    selected_key = str(winner["model_key"])
    selected_variant = str(winner["training_variant"])
    selected_threshold = float(winner["validation_threshold_selection"]["selected_threshold"])
    selected_estimator = fitted_estimators[(selected_key, selected_variant)]

    # Phase 3: Evaluate the selected model ONCE on the untouched chronological test split.
    test_scores = selected_estimator.predict_proba(x_test)[:, 1]
    test_metrics_selected = compute_binary_metrics(
        y_test, test_scores, threshold=selected_threshold
    )
    test_metrics_at_0_50 = compute_binary_metrics(
        y_test, test_scores, threshold=DEFAULT_REFERENCE_THRESHOLD
    )
    test_calibration = compute_calibration_diagnostics(y_test, test_scores)

    # Read-only secondary diagnostic slice (never used for selection or tuning).
    nontime_dup_diag = compute_non_time_duplicate_diagnostic_slice(
        split.train,
        split.test,
        y_test,
        test_scores,
        threshold=selected_threshold,
    )

    trained_at_utc = datetime.now(tz=UTC).isoformat()
    env_info = _build_environment_info()

    split_metadata = {
        "strategy": split_summary["strategy"],
        "group_boundary_timestamps": split.boundaries.group_boundary_timestamps,
        "train_rows": split.boundaries.train_rows,
        "validation_rows": split.boundaries.validation_rows,
        "test_rows": split.boundaries.test_rows,
        "train_fraud_count": split.boundaries.train_fraud_count,
        "validation_fraud_count": split.boundaries.validation_fraud_count,
        "test_fraud_count": split.boundaries.test_fraud_count,
        "train_time_range_seconds": list(split.boundaries.train_time_range),
        "validation_time_range_seconds": list(split.boundaries.validation_time_range),
        "test_time_range_seconds": list(split.boundaries.test_time_range),
        "train_row_id_sha256": split.boundaries.train_row_id_sha256,
        "validation_row_id_sha256": split.boundaries.validation_row_id_sha256,
        "test_row_id_sha256": split.boundaries.test_row_id_sha256,
        "verification_all_passed": verification["all_checks_passed"],
    }

    artifact_metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_key": selected_key,
        "model_name": winner["model_name"],
        "training_variant": selected_variant,
        "random_state": random_state,
        "feature_names": list(ULB_FEATURE_COLUMNS),
        "feature_order": list(ULB_FEATURE_COLUMNS),
        "target_column": ULB_TARGET_COLUMN,
        "metadata_columns": [ORIGINAL_ROW_ID_COLUMN],
        "model_config": winner["model_config"],
        "convergence_warning_count": winner["convergence_warning_count"],
        "convergence_warning_messages": winner["convergence_warning_messages"],
        "selected_threshold": selected_threshold,
        "threshold_selection_criterion": winner["validation_threshold_selection"]["criterion"],
        "threshold_selection_split": "validation_only",
        "score_type": SCORE_TYPE_UNCALIBRATED,
        "is_calibrated_probability": False,
        "dataset_provenance": provenance.to_dict(),
        "split_metadata": split_metadata,
        "trained_at_utc": trained_at_utc,
        "environment": env_info,
    }

    models_path = Path(models_dir)
    artifact_path = models_path / f"supervised_v1.0.0_{selected_key}_{selected_variant}.joblib"
    manifest_path = models_path / "supervised_v1.0.0_manifest.json"
    save_model_artifact(
        selected_estimator,
        artifact_metadata,
        artifact_path,
        manifest_path=manifest_path,
    )

    reports_path = Path(reports_dir)
    comparison_path = reports_path / "day3_model_comparison.json"
    evaluation_path = reports_path / "day3_evaluation_summary.json"
    duplicate_path = reports_path / "day3_duplicate_experiment.json"

    comparison_payload: dict[str, Any] = {
        "generated_at_utc": trained_at_utc,
        "model_version": MODEL_VERSION,
        "selection_basis": "validation_only",
        "selection_metric_primary": "average_precision_pr_auc",
        "selection_tie_breakers": [
            "validation_f1_at_selected_threshold",
            "lower_validation_false_positives",
            "prefer_original_training_split",
        ],
        "test_used_for_selection": False,
        "test_used_for_threshold_tuning": False,
        "dataset_provenance": provenance.to_dict(),
        "split_metadata": split_metadata,
        "selected_winner": {
            "model_key": selected_key,
            "model_name": winner["model_name"],
            "training_variant": selected_variant,
            "selected_threshold": selected_threshold,
            "validation_average_precision": winner["validation_metrics_at_selected_threshold"][
                "average_precision"
            ],
            "validation_f1_score": winner["validation_metrics_at_selected_threshold"]["f1_score"],
            "validation_recall": winner["validation_metrics_at_selected_threshold"]["recall"],
            "validation_precision": winner["validation_metrics_at_selected_threshold"]["precision"],
        },
        "candidates": candidates,
    }

    duplicate_payload: dict[str, Any] = {
        "generated_at_utc": trained_at_utc,
        "model_version": MODEL_VERSION,
        "approved_policy": split_summary["approved_duplicate_benchmark_policy"],
        "dataset_quality_duplicate_counts": {
            "exact_duplicate_row_count": quality_report.duplicate_row_count,
            "exact_duplicate_rows_in_groups": quality_report.duplicate_rows_in_groups,
            "exact_duplicate_fraud_count": quality_report.duplicate_fraud_count,
            "exact_duplicate_legitimate_count": quality_report.duplicate_legitimate_count,
            "conflicting_label_group_count": quality_report.conflicting_label_group_count,
        },
        "training_deduplication": dedup_summary,
        "validation_and_test_modified": False,
        "validation_comparison_by_model": [
            _variant_comparison_delta(candidates, "logistic_regression"),
            _variant_comparison_delta(candidates, "random_forest"),
        ],
        "selected_training_variant": selected_variant,
        "selection_basis": "validation_only",
    }

    evaluation_payload: dict[str, Any] = {
        "generated_at_utc": trained_at_utc,
        "model_version": MODEL_VERSION,
        "dataset_provenance": provenance.to_dict(),
        "split_metadata": split_metadata,
        "artifact_path": str(artifact_path.name),
        "manifest_path": str(manifest_path.name),
        "environment": env_info,
        "leakage_checks": {
            "class_excluded_from_features": True,
            "original_row_id_excluded_from_features": True,
            "feature_count": len(ULB_FEATURE_COLUMNS),
            "feature_order": list(ULB_FEATURE_COLUMNS),
            "preprocessing_fit_on_train_only": True,
            "chronological_split_preserved": True,
            "test_used_for_selection_or_tuning": False,
            "train_val_row_id_disjoint": True,
            "train_test_row_id_disjoint": True,
            "val_test_row_id_disjoint": True,
            "validation_row_id_count": int(len(val_row_ids)),
            "test_row_id_count": int(len(test_row_ids)),
        },
        "selected_model": {
            "model_key": selected_key,
            "model_name": winner["model_name"],
            "training_variant": selected_variant,
            "selected_threshold": selected_threshold,
            "threshold_selection": winner["validation_threshold_selection"],
            "convergence_warning_count": winner["convergence_warning_count"],
            "convergence_warning_messages": winner["convergence_warning_messages"],
            "validation_metrics_at_selected_threshold": winner[
                "validation_metrics_at_selected_threshold"
            ],
            "validation_metrics_at_0_50": winner["validation_metrics_at_0_50"],
            "calibration": winner["calibration"],
        },
        "test_evaluation": {
            "row_count": int(len(y_test)),
            "original_row_id_count": int(len(test_row_ids)),
            "original_row_id_sha256": _row_id_fingerprint(test_row_ids),
            "evaluated_once_with_frozen_validation_threshold": True,
            "metrics_at_selected_threshold": test_metrics_selected,
            "metrics_at_0_50_reference_only": test_metrics_at_0_50,
            "calibration": test_calibration,
        },
        "non_time_duplicate_diagnostic": nontime_dup_diag,
        "terminology_note": (
            "All model scores from class-weighted Logistic Regression and Random Forest are "
            "uncalibrated model scores, NOT calibrated fraud probabilities. Outputs are "
            "human-review triage recommendations only."
        ),
    }

    _write_json(comparison_path, comparison_payload)
    _write_json(evaluation_path, evaluation_payload)
    _write_json(duplicate_path, duplicate_payload)

    return Day3PipelineResult(
        artifact_path=artifact_path,
        manifest_path=manifest_path,
        comparison_report_path=comparison_path,
        evaluation_report_path=evaluation_path,
        duplicate_report_path=duplicate_path,
        selected_model_key=selected_key,
        selected_training_variant=selected_variant,
        selected_threshold=selected_threshold,
        validation_summary=winner["validation_metrics_at_selected_threshold"],
        test_summary=test_metrics_selected,
    )
