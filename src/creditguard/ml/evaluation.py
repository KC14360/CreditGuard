"""Imbalanced evaluation metrics, validation threshold tuning, and calibration checks."""

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from creditguard.data.audit import NON_TIME_FEATURE_COLUMNS

SCORE_TYPE_UNCALIBRATED = "uncalibrated_class_weighted_score"
VALID_SCORE_TYPES: frozenset[str] = frozenset({SCORE_TYPE_UNCALIBRATED})
DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(
    round(float(v), 4)
    for v in np.unique(
        np.concatenate(
            [
                np.linspace(0.05, 0.95, 19),
                np.array([0.01, 0.02, 0.03, 0.96, 0.97, 0.98, 0.99, 0.995]),
            ]
        )
    )
)


def _safe_float(value: float) -> float:
    """Convert numpy float to a finite Python float."""
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Non-finite metric value computed: {result}")
    return result


def validate_threshold(threshold: Any) -> float:
    """Validate that a decision threshold is a finite number strictly in (0, 1)."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)):
        raise ValueError(
            f"Threshold must be a numeric value strictly in (0, 1); got {threshold!r}."
        )
    if isinstance(threshold, np.bool_):
        raise ValueError(
            f"Threshold must be a numeric value strictly in (0, 1); got {threshold!r}."
        )
    value = float(threshold)
    if not math.isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(
            f"Threshold must be finite and strictly in (0, 1); got {threshold!r}."
        )
    return value


def validate_score_array(y_score: Any) -> np.ndarray:
    """Validate that model scores are a non-empty 1-D finite float array in [0, 1]."""
    arr = np.asarray(y_score)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Prediction scores must be a non-empty 1-D array.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError("Prediction scores must be numeric and non-boolean.")
    float_scores = arr.astype(np.float64, copy=False)
    if not np.isfinite(float_scores).all():
        raise ValueError("Prediction scores contain NaN or infinite values.")
    if np.any(float_scores < 0.0) or np.any(float_scores > 1.0):
        raise ValueError("Prediction scores must lie within the [0, 1] range.")
    return float_scores


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute imbalanced binary classification metrics at a fixed score threshold."""
    validated_threshold = validate_threshold(threshold)
    validated_scores = validate_score_array(y_score)
    if len(y_true) == 0 or len(y_true) != len(validated_scores):
        raise ValueError("y_true and y_score must be non-empty and equal length.")

    y_pred = (validated_scores >= validated_threshold).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    total = int(len(y_true))
    positives = int((y_true == 1).sum())
    predicted_positives = int(tp + fp)
    prevalence = positives / total

    unique_classes = set(np.unique(y_true).tolist())
    ap = _safe_float(average_precision_score(y_true, validated_scores)) if positives > 0 else 0.0
    roc = (
        _safe_float(roc_auc_score(y_true, validated_scores))
        if unique_classes == {0, 1}
        else 0.0
    )

    return {
        "threshold": round(validated_threshold, 6),
        "sample_count": total,
        "positive_count": positives,
        "negative_count": total - positives,
        "fraud_prevalence": round(_safe_float(prevalence), 8),
        "fraud_percentage": round(_safe_float(prevalence * 100.0), 6),
        "average_precision": round(ap, 6),
        "roc_auc": round(roc, 6),
        "precision": round(_safe_float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(_safe_float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(_safe_float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "predicted_positives": predicted_positives,
        "alert_rate": round(_safe_float(predicted_positives / total), 6),
        "false_positives": fp,
        "false_negatives": fn,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy_context_only": round(_safe_float((tp + tn) / total), 6),
        "score_type": SCORE_TYPE_UNCALIBRATED,
    }


def select_threshold_on_validation(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    *,
    grid: tuple[float, ...] = DEFAULT_THRESHOLD_GRID,
) -> dict[str, Any]:
    """Select an operating threshold on validation data only by maximizing F1-score.

    Tie-breaking rule (deterministic):
    1. Higher validation F1-score
    2. Higher validation recall
    3. Fewer false positives (lower alert burden)
    4. Higher threshold (more conservative flagging)
    """
    grid_results: list[dict[str, Any]] = []
    for threshold in grid:
        metrics = compute_binary_metrics(y_val, val_scores, threshold=float(threshold))
        grid_results.append(
            {
                "threshold": metrics["threshold"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "predicted_positives": metrics["predicted_positives"],
                "alert_rate": metrics["alert_rate"],
                "false_positives": metrics["false_positives"],
                "false_negatives": metrics["false_negatives"],
                "tp": metrics["confusion_matrix"]["tp"],
            }
        )

    best = max(
        grid_results,
        key=lambda row: (
            row["f1_score"],
            row["recall"],
            -row["false_positives"],
            row["threshold"],
        ),
    )

    recall_80_candidates = [row for row in grid_results if row["recall"] >= 0.80]
    recall_80_ref = (
        max(
            recall_80_candidates,
            key=lambda row: (row["precision"], -row["false_positives"], row["threshold"]),
        )
        if recall_80_candidates
        else None
    )

    return {
        "selection_split": "validation_only",
        "criterion": "max_f1_score_with_recall_then_low_fp_tiebreak",
        "rationale": (
            "On severe class imbalance (~0.13% fraud in validation), maximizing F1 balances "
            "fraud capture (recall) against analyst investigation load (precision / false "
            "positives). Ties favor higher recall, then fewer false positives, then a higher "
            "threshold."
        ),
        "selected_threshold": best["threshold"],
        "selected_precision": best["precision"],
        "selected_recall": best["recall"],
        "selected_f1": best["f1_score"],
        "selected_predicted_positives": best["predicted_positives"],
        "selected_false_positives": best["false_positives"],
        "selected_false_negatives": best["false_negatives"],
        "reference_recall_at_least_0_80": recall_80_ref,
        "grid_results": grid_results,
    }


def compute_calibration_diagnostics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Assess score calibration honestly without assuming probabilities are calibrated."""
    clipped = np.clip(y_score.astype(np.float64), 1e-7, 1.0 - 1e-7)
    brier = _safe_float(brier_score_loss(y_true, clipped))
    ll = _safe_float(log_loss(y_true, clipped, labels=[0, 1]))
    mean_score = _safe_float(float(np.mean(y_score)))
    observed_rate = _safe_float(float(np.mean(y_true)))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability_bins: list[dict[str, Any]] = []
    ece = 0.0
    total = float(len(y_true))

    for i in range(n_bins):
        low = float(bin_edges[i])
        high = float(bin_edges[i + 1])
        if i == n_bins - 1:
            mask = (y_score >= low) & (y_score <= high)
        else:
            mask = (y_score >= low) & (y_score < high)
        count = int(mask.sum())
        if count > 0:
            bin_mean_score = float(np.mean(y_score[mask]))
            bin_obs_rate = float(np.mean(y_true[mask]))
            ece += (count / total) * abs(bin_mean_score - bin_obs_rate)
            reliability_bins.append(
                {
                    "bin_lower": round(low, 4),
                    "bin_upper": round(high, 4),
                    "count": count,
                    "positive_count": int((y_true[mask] == 1).sum()),
                    "mean_score": round(_safe_float(bin_mean_score), 6),
                    "observed_fraud_rate": round(_safe_float(bin_obs_rate), 6),
                    "abs_gap": round(_safe_float(abs(bin_mean_score - bin_obs_rate)), 6),
                }
            )
        else:
            reliability_bins.append(
                {
                    "bin_lower": round(low, 4),
                    "bin_upper": round(high, 4),
                    "count": 0,
                    "positive_count": 0,
                    "mean_score": None,
                    "observed_fraud_rate": None,
                    "abs_gap": None,
                }
            )

    return {
        "is_calibrated_probability": False,
        "score_type": SCORE_TYPE_UNCALIBRATED,
        "caveat": (
            "Raw predict_proba outputs from class-weighted models (class_weight='balanced' "
            "or 'balanced_subsample') reflect re-weighted training odds and are NOT calibrated "
            "fraud probabilities. Do not interpret them as true posterior probabilities."
        ),
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6),
        "expected_calibration_error": round(_safe_float(ece), 6),
        "mean_predicted_score": round(mean_score, 6),
        "observed_fraud_prevalence": round(observed_rate, 8),
        "mean_score_to_prevalence_ratio": (
            round(_safe_float(mean_score / observed_rate), 4) if observed_rate > 0 else None
        ),
        "n_bins": n_bins,
        "reliability_bins": reliability_bins,
    }


def compute_non_time_duplicate_diagnostic_slice(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Read-only diagnostic excluding test rows matching train on V1..V28 + Amount.

    Never used for model selection or threshold tuning; supplements primary untouched
    test evaluation per the Day 2 cross-partition duplicate audit.
    """
    cols = list(NON_TIME_FEATURE_COLUMNS)
    train_keys = pd.MultiIndex.from_frame(train_df.loc[:, cols])
    test_keys = pd.MultiIndex.from_frame(test_df.loc[:, cols])
    overlap_mask = np.asarray(test_keys.isin(train_keys), dtype=bool)
    keep_mask = ~overlap_mask

    overlap_count = int(overlap_mask.sum())
    overlap_fraud = int((y_test[overlap_mask] == 1).sum())
    keep_count = int(keep_mask.sum())

    slice_metrics = (
        compute_binary_metrics(y_test[keep_mask], test_scores[keep_mask], threshold=threshold)
        if keep_count > 0
        else None
    )

    return {
        "purpose": "read_only_diagnostic_not_used_for_selection_or_tuning",
        "columns_checked": cols,
        "total_test_rows": int(len(test_df)),
        "excluded_overlapping_test_rows": overlap_count,
        "excluded_overlapping_fraud_rows": overlap_fraud,
        "retained_test_rows": keep_count,
        "metrics_without_overlapping_rows": slice_metrics,
    }


def build_predictions_frame(
    original_row_ids: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float,
    score_type: str = SCORE_TYPE_UNCALIBRATED,
) -> pd.DataFrame:
    """Create a schema-consistent prediction table preserving original_row_id."""
    validated_threshold = validate_threshold(threshold)
    validated_scores = validate_score_array(y_score)
    row_ids = np.asarray(original_row_ids)
    if row_ids.ndim != 1 or len(row_ids) != len(validated_scores):
        raise ValueError("original_row_ids and y_score must be 1-D arrays of equal length.")
    if score_type not in VALID_SCORE_TYPES:
        raise ValueError(
            f"Invalid score_type {score_type!r}; expected one of {sorted(VALID_SCORE_TYPES)}."
        )
    return pd.DataFrame(
        {
            "original_row_id": row_ids.astype(np.int64, copy=True),
            "raw_score": validated_scores.astype(np.float64, copy=True),
            "flagged": (validated_scores >= validated_threshold).astype(bool),
            "score_type": score_type,
        }
    )
