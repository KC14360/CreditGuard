"""Supervised fraud classification pipeline for CreditGuard Day 3."""

from creditguard.ml.artifacts import (
    MODEL_VERSION,
    load_model_artifact,
    predict_with_artifact,
    save_model_artifact,
)
from creditguard.ml.evaluation import (
    SCORE_TYPE_UNCALIBRATED,
    VALID_SCORE_TYPES,
    build_predictions_frame,
    compute_binary_metrics,
    compute_calibration_diagnostics,
    compute_non_time_duplicate_diagnostic_slice,
    select_threshold_on_validation,
    validate_score_array,
    validate_threshold,
)
from creditguard.ml.features import (
    ORIGINAL_ROW_ID_COLUMN,
    deduplicate_training_split,
    extract_features_and_metadata,
    validate_feature_matrix,
)
from creditguard.ml.models import (
    DEFAULT_RANDOM_STATE,
    ModelFitResult,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    fit_model_with_warning_capture,
)
from creditguard.ml.pipeline import Day3PipelineResult, run_day3_pipeline

__all__ = [
    "DEFAULT_RANDOM_STATE",
    "MODEL_VERSION",
    "ORIGINAL_ROW_ID_COLUMN",
    "SCORE_TYPE_UNCALIBRATED",
    "VALID_SCORE_TYPES",
    "Day3PipelineResult",
    "ModelFitResult",
    "build_logistic_regression_pipeline",
    "build_predictions_frame",
    "build_random_forest_pipeline",
    "compute_binary_metrics",
    "compute_calibration_diagnostics",
    "compute_non_time_duplicate_diagnostic_slice",
    "deduplicate_training_split",
    "extract_features_and_metadata",
    "fit_model_with_warning_capture",
    "load_model_artifact",
    "predict_with_artifact",
    "run_day3_pipeline",
    "save_model_artifact",
    "select_threshold_on_validation",
    "validate_feature_matrix",
    "validate_score_array",
    "validate_threshold",
]
