"""Isolation Forest anomaly detector, normalizer, and train-legitimate feature stats (Day 4)."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from creditguard.data.ulb_loader import ULB_FEATURE_COLUMNS, ULB_PCA_COLUMNS
from creditguard.ml.features import extract_features_and_metadata, validate_feature_matrix
from creditguard.ml.models import DEFAULT_RANDOM_STATE

ANOMALY_MODEL_VERSION = "day4-isolation-forest-1.0.0"
ANOMALY_SCORE_TYPE = "isolation_forest_anomaly_index_0_100"
REFERENCE_POPULATION_TRAIN_LEGIT = "train_legitimate_only"

DEFAULT_ISO_N_ESTIMATORS = 200
DEFAULT_ISO_MAX_SAMPLES = 256
DEFAULT_ANOMALY_LOW_PERCENTILE = 1.0
DEFAULT_ANOMALY_HIGH_PERCENTILE = 99.0


def _validate_real_number(value: Any, *, field_name: str) -> float:
    """Validate that value is a finite non-boolean numeric scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{field_name} must be a finite numeric value; got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite; got {value!r}.")
    return result


def validate_raw_anomaly_scores(raw_scores: Any) -> np.ndarray:
    """Validate that raw anomaly scores are a non-empty 1-D finite numeric array."""
    arr = np.asarray(raw_scores)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Raw anomaly scores must be a non-empty 1-D array.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError("Raw anomaly scores must be numeric and non-boolean.")
    values = arr.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Raw anomaly scores contain NaN or infinite values.")
    return values


def compute_distribution_summary(values: np.ndarray) -> dict[str, float]:
    """Compute finite descriptive quantiles and moments for a 1-D numeric array."""
    arr = validate_raw_anomaly_scores(values)
    quantiles = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.5, 99.9)
    q_values = np.percentile(arr, quantiles)
    summary: dict[str, float] = {
        "min": round(float(np.min(arr)), 6),
        "p01": round(float(q_values[0]), 6),
        "p05": round(float(q_values[1]), 6),
        "p25": round(float(q_values[2]), 6),
        "p50": round(float(q_values[3]), 6),
        "p75": round(float(q_values[4]), 6),
        "p95": round(float(q_values[5]), 6),
        "p99": round(float(q_values[6]), 6),
        "p99_5": round(float(q_values[7]), 6),
        "p99_9": round(float(q_values[8]), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
    }
    return summary


@dataclass(frozen=True)
class AnomalyNormalizer:
    """Robust percentile min-max normalizer fitted strictly on legitimate training scores."""

    method: str
    reference_population: str
    low_percentile: float
    high_percentile: float
    raw_low: float
    raw_high: float
    reference_sample_count: int
    summary_stats: dict[str, float]

    def __post_init__(self) -> None:
        if self.reference_population != REFERENCE_POPULATION_TRAIN_LEGIT:
            raise ValueError(
                f"AnomalyNormalizer reference_population must be "
                f"'{REFERENCE_POPULATION_TRAIN_LEGIT}'."
            )
        low_p = _validate_real_number(self.low_percentile, field_name="low_percentile")
        high_p = _validate_real_number(self.high_percentile, field_name="high_percentile")
        if not (0.0 < low_p < high_p < 100.0):
            raise ValueError(
                "Percentiles must satisfy 0 < low_percentile < high_percentile < 100."
            )
        raw_low = _validate_real_number(self.raw_low, field_name="raw_low")
        raw_high = _validate_real_number(self.raw_high, field_name="raw_high")
        if raw_high <= raw_low:
            raise ValueError(
                f"AnomalyNormalizer requires positive spread (raw_high={raw_high} "
                f"<= raw_low={raw_low})."
            )
        if (
            not isinstance(self.reference_sample_count, int)
            or isinstance(self.reference_sample_count, bool)
            or self.reference_sample_count <= 0
        ):
            raise ValueError("reference_sample_count must be a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalizer parameters to a JSON-compatible dictionary."""
        return {
            "method": self.method,
            "reference_population": self.reference_population,
            "low_percentile": float(self.low_percentile),
            "high_percentile": float(self.high_percentile),
            "raw_low": float(self.raw_low),
            "raw_high": float(self.raw_high),
            "reference_sample_count": int(self.reference_sample_count),
            "summary_stats": dict(self.summary_stats),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AnomalyNormalizer":
        """Reconstruct and validate an AnomalyNormalizer from artifact metadata."""
        if not isinstance(payload, dict):
            raise ValueError("normalizer metadata must be a dictionary.")
        required = (
            "method",
            "reference_population",
            "low_percentile",
            "high_percentile",
            "raw_low",
            "raw_high",
            "reference_sample_count",
            "summary_stats",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError("normalizer metadata missing key(s): " + ", ".join(missing))
        return cls(
            method=str(payload["method"]),
            reference_population=str(payload["reference_population"]),
            low_percentile=payload["low_percentile"],
            high_percentile=payload["high_percentile"],
            raw_low=payload["raw_low"],
            raw_high=payload["raw_high"],
            reference_sample_count=payload["reference_sample_count"],
            summary_stats=dict(payload["summary_stats"]),
        )


@dataclass(frozen=True)
class FeatureReferenceStats:
    """Train-legitimate feature distribution statistics for grounded reason codes."""

    reference_population: str
    reference_sample_count: int
    time_min: float
    time_max: float
    amount_median: float
    amount_iqr: float
    amount_p95: float
    amount_p99: float
    pca_mean: dict[str, float]
    pca_std: dict[str, float]
    pca_p01: dict[str, float]
    pca_p99: dict[str, float]

    def __post_init__(self) -> None:
        if self.reference_population != REFERENCE_POPULATION_TRAIN_LEGIT:
            raise ValueError(
                f"FeatureReferenceStats reference_population must be "
                f"'{REFERENCE_POPULATION_TRAIN_LEGIT}'."
            )
        if (
            not isinstance(self.reference_sample_count, int)
            or isinstance(self.reference_sample_count, bool)
            or self.reference_sample_count <= 0
        ):
            raise ValueError("reference_sample_count must be a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize feature reference stats to a JSON-compatible dictionary."""
        return {
            "reference_population": self.reference_population,
            "reference_sample_count": int(self.reference_sample_count),
            "time_min": float(self.time_min),
            "time_max": float(self.time_max),
            "amount_median": float(self.amount_median),
            "amount_iqr": float(self.amount_iqr),
            "amount_p95": float(self.amount_p95),
            "amount_p99": float(self.amount_p99),
            "pca_mean": dict(self.pca_mean),
            "pca_std": dict(self.pca_std),
            "pca_p01": dict(self.pca_p01),
            "pca_p99": dict(self.pca_p99),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureReferenceStats":
        """Reconstruct and validate FeatureReferenceStats from artifact metadata."""
        if not isinstance(payload, dict):
            raise ValueError("feature_reference_stats metadata must be a dictionary.")
        required = (
            "reference_population",
            "reference_sample_count",
            "time_min",
            "time_max",
            "amount_median",
            "amount_iqr",
            "amount_p95",
            "amount_p99",
            "pca_mean",
            "pca_std",
            "pca_p01",
            "pca_p99",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(
                "feature_reference_stats metadata missing key(s): " + ", ".join(missing)
            )
        return cls(
            reference_population=str(payload["reference_population"]),
            reference_sample_count=payload["reference_sample_count"],
            time_min=_validate_real_number(payload["time_min"], field_name="time_min"),
            time_max=_validate_real_number(payload["time_max"], field_name="time_max"),
            amount_median=_validate_real_number(
                payload["amount_median"], field_name="amount_median"
            ),
            amount_iqr=_validate_real_number(payload["amount_iqr"], field_name="amount_iqr"),
            amount_p95=_validate_real_number(payload["amount_p95"], field_name="amount_p95"),
            amount_p99=_validate_real_number(payload["amount_p99"], field_name="amount_p99"),
            pca_mean={str(k): float(v) for k, v in dict(payload["pca_mean"]).items()},
            pca_std={str(k): float(v) for k, v in dict(payload["pca_std"]).items()},
            pca_p01={str(k): float(v) for k, v in dict(payload["pca_p01"]).items()},
            pca_p99={str(k): float(v) for k, v in dict(payload["pca_p99"]).items()},
        )


def extract_legitimate_training_features(
    train_df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = ULB_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    """Extract feature-only legitimate (Class == 0) training rows without mutation."""
    x_train, y_train, row_ids = extract_features_and_metadata(
        train_df,
        feature_columns=feature_columns,
    )
    legit_mask = y_train == 0
    legit_count = int(legit_mask.sum())
    if legit_count == 0:
        raise ValueError("Training split contains zero legitimate (Class == 0) rows.")

    x_legit = x_train.loc[legit_mask].copy()
    legit_row_ids = row_ids[legit_mask].copy()
    stats = {
        "total_training_rows": int(len(train_df)),
        "legitimate_training_rows": legit_count,
        "excluded_fraud_rows": int(len(train_df) - legit_count),
    }
    return x_legit, legit_row_ids, stats


def build_isolation_forest_pipeline(
    *,
    n_estimators: int = DEFAULT_ISO_N_ESTIMATORS,
    max_samples: int | str = DEFAULT_ISO_MAX_SAMPLES,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> Pipeline:
    """Build an IsolationForest Pipeline (no scaler required for axis-aligned tree splits).

    contamination='auto' avoids leaking fraud prevalence into the estimator and we score
    with negated score_samples(X), which is independent of contamination/offset_.
    """
    return Pipeline(
        steps=[
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=n_estimators,
                    max_samples=max_samples,
                    contamination="auto",
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


def score_raw_anomaly(
    pipeline: Pipeline,
    df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = ULB_FEATURE_COLUMNS,
) -> np.ndarray:
    """Compute negated IsolationForest score_samples (higher = more anomalous)."""
    x_df = validate_feature_matrix(df, feature_columns=feature_columns)
    raw = -np.asarray(pipeline.score_samples(x_df), dtype=np.float64)
    return validate_raw_anomaly_scores(raw)


def fit_anomaly_normalizer(
    raw_legit_scores: np.ndarray,
    *,
    low_percentile: float = DEFAULT_ANOMALY_LOW_PERCENTILE,
    high_percentile: float = DEFAULT_ANOMALY_HIGH_PERCENTILE,
) -> AnomalyNormalizer:
    """Fit percentile min-max scaling bounds strictly on legitimate training anomaly scores."""
    low_p = _validate_real_number(low_percentile, field_name="low_percentile")
    high_p = _validate_real_number(high_percentile, field_name="high_percentile")
    if not (0.0 < low_p < high_p < 100.0):
        raise ValueError("Percentiles must satisfy 0 < low_percentile < high_percentile < 100.")

    scores = validate_raw_anomaly_scores(raw_legit_scores)
    raw_low = float(np.percentile(scores, low_p))
    raw_high = float(np.percentile(scores, high_p))
    if raw_high <= raw_low:
        raise ValueError(
            "Cannot fit AnomalyNormalizer: zero spread between reference percentiles "
            f"(p{low_p}={raw_low}, p{high_p}={raw_high})."
        )

    return AnomalyNormalizer(
        method="percentile_min_max_clipped_0_100",
        reference_population=REFERENCE_POPULATION_TRAIN_LEGIT,
        low_percentile=low_p,
        high_percentile=high_p,
        raw_low=raw_low,
        raw_high=raw_high,
        reference_sample_count=int(scores.size),
        summary_stats=compute_distribution_summary(scores),
    )


def normalize_anomaly_scores(
    raw_scores: Any,
    normalizer: AnomalyNormalizer,
) -> np.ndarray:
    """Transform raw anomaly scores onto a comparable 0–100 anomaly index."""
    scores = validate_raw_anomaly_scores(raw_scores)
    span = normalizer.raw_high - normalizer.raw_low
    scaled = 100.0 * (scores - normalizer.raw_low) / span
    return np.clip(scaled, 0.0, 100.0)


def fit_feature_reference_stats(x_legit: pd.DataFrame) -> FeatureReferenceStats:
    """Fit train-legitimate feature reference statistics for explainable reason codes."""
    clean_x = validate_feature_matrix(x_legit)
    if len(clean_x) == 0:
        raise ValueError("Cannot fit feature reference stats on an empty DataFrame.")

    amount_values = clean_x["Amount"].to_numpy(dtype=np.float64, copy=False)
    time_values = clean_x["Time"].to_numpy(dtype=np.float64, copy=False)
    q25, q50, q75, q95, q99 = np.percentile(amount_values, [25.0, 50.0, 75.0, 95.0, 99.0])

    pca_mean: dict[str, float] = {}
    pca_std: dict[str, float] = {}
    pca_p01: dict[str, float] = {}
    pca_p99: dict[str, float] = {}
    for col in ULB_PCA_COLUMNS:
        vals = clean_x[col].to_numpy(dtype=np.float64, copy=False)
        p01, p99 = np.percentile(vals, [1.0, 99.0])
        pca_mean[col] = round(float(np.mean(vals)), 6)
        pca_std[col] = round(float(np.std(vals)), 6)
        pca_p01[col] = round(float(p01), 6)
        pca_p99[col] = round(float(p99), 6)

    return FeatureReferenceStats(
        reference_population=REFERENCE_POPULATION_TRAIN_LEGIT,
        reference_sample_count=int(len(clean_x)),
        time_min=round(float(np.min(time_values)), 6),
        time_max=round(float(np.max(time_values)), 6),
        amount_median=round(float(q50), 6),
        amount_iqr=round(float(q75 - q25), 6),
        amount_p95=round(float(q95), 6),
        amount_p99=round(float(q99), 6),
        pca_mean=pca_mean,
        pca_std=pca_std,
        pca_p01=pca_p01,
        pca_p99=pca_p99,
    )
