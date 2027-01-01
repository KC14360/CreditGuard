"""Combined transaction-risk scoring engine, risk bands, and reason codes (Day 4)."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from creditguard.data.ulb_loader import ULB_PCA_COLUMNS
from creditguard.ml.anomaly import (
    AnomalyNormalizer,
    FeatureReferenceStats,
    normalize_anomaly_scores,
    validate_raw_anomaly_scores,
)
from creditguard.ml.evaluation import validate_score_array, validate_threshold
from creditguard.ml.features import validate_feature_matrix

SUPERVISED_RESCALED_SCORE_TYPE = "uncalibrated_rf_score_0_100"
COMPOSITE_SCORE_TYPE = "composite_triage_score_0_100"

DEFAULT_SUPERVISED_WEIGHT = 0.70
DEFAULT_ANOMALY_WEIGHT = 0.30
DEFAULT_MEDIUM_BAND_THRESHOLD = 30.0
DEFAULT_HIGH_BAND_THRESHOLD = 60.0

DEFAULT_SUPERVISED_ELEVATED_SCORE = 15.0
DEFAULT_SUPERVISED_HIGH_SCORE = 60.0
DEFAULT_ANOMALY_ELEVATED_SCORE = 65.0
DEFAULT_ANOMALY_HIGH_SCORE = 85.0
DEFAULT_PCA_Z_THRESHOLD = 4.0
MAX_REPORTED_PCA_OUTLIERS = 3

VALID_RISK_BANDS: tuple[str, ...] = ("Low", "Medium", "High")

_HUMAN_REVIEW_RECOMMENDATIONS: dict[str, str] = {
    "Low": (
        "No immediate escalation; retain in standard monitoring queue "
        "(human-review recommendation only)."
    ),
    "Medium": (
        "Queue for secondary human analyst review; inspect observed features and signal "
        "drivers before taking any operational decision."
    ),
    "High": (
        "Prioritize for prompt human analyst investigation; do not auto-block or "
        "auto-decline payments."
    ),
}


def _validate_finite_scalar(value: Any, *, field_name: str) -> float:
    """Validate that value is a finite non-boolean numeric scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{field_name} must be a finite numeric value; got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite; got {value!r}.")
    return result


def _validate_score_0_100(scores: Any, *, field_name: str) -> np.ndarray:
    """Validate a non-empty 1-D finite numeric array lying within [0, 100]."""
    arr = np.asarray(scores)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{field_name} must be a non-empty 1-D array.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{field_name} must be numeric and non-boolean.")
    values = arr.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{field_name} contains NaN or infinite values.")
    if np.any(values < 0.0) or np.any(values > 100.0):
        raise ValueError(f"{field_name} must lie within [0, 100].")
    return values


@dataclass(frozen=True)
class RiskWeights:
    """Configurable POC weighting for the combined triage score (must sum to 1.0)."""

    supervised_weight: float = DEFAULT_SUPERVISED_WEIGHT
    anomaly_weight: float = DEFAULT_ANOMALY_WEIGHT

    def __post_init__(self) -> None:
        w_sup = _validate_finite_scalar(self.supervised_weight, field_name="supervised_weight")
        w_anom = _validate_finite_scalar(self.anomaly_weight, field_name="anomaly_weight")
        if w_sup < 0.0 or w_sup > 1.0 or w_anom < 0.0 or w_anom > 1.0:
            raise ValueError("Risk weights must each lie within [0.0, 1.0].")
        if abs((w_sup + w_anom) - 1.0) > 1e-6:
            raise ValueError(f"Risk weights must sum to 1.0 (got {w_sup + w_anom:.6f}).")

    def to_dict(self) -> dict[str, Any]:
        """Serialize weights with explicit POC-assumption disclaimer."""
        return {
            "supervised_weight": float(self.supervised_weight),
            "anomaly_weight": float(self.anomaly_weight),
            "formula": "risk_score = supervised_weight * supervised_score "
            "+ anomaly_weight * anomaly_score",
            "is_poc_assumption": True,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RiskWeights":
        """Reconstruct and validate RiskWeights from artifact metadata."""
        if not isinstance(payload, dict):
            raise ValueError("risk_weights metadata must be a dictionary.")
        if "supervised_weight" not in payload or "anomaly_weight" not in payload:
            raise ValueError(
                "risk_weights metadata must include 'supervised_weight' and 'anomaly_weight'."
            )
        return cls(
            supervised_weight=payload["supervised_weight"],
            anomaly_weight=payload["anomaly_weight"],
        )


@dataclass(frozen=True)
class RiskBandConfig:
    """Configurable Low / Medium / High risk-band thresholds on the 0–100 triage scale."""

    medium_threshold: float = DEFAULT_MEDIUM_BAND_THRESHOLD
    high_threshold: float = DEFAULT_HIGH_BAND_THRESHOLD

    def __post_init__(self) -> None:
        med = _validate_finite_scalar(self.medium_threshold, field_name="medium_threshold")
        high = _validate_finite_scalar(self.high_threshold, field_name="high_threshold")
        if not (0.0 < med < high < 100.0):
            raise ValueError(
                "Risk band thresholds must satisfy 0 < medium_threshold < high_threshold < 100."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize risk-band thresholds and boundary semantics."""
        return {
            "medium_threshold": float(self.medium_threshold),
            "high_threshold": float(self.high_threshold),
            "low_range": f"[0, {self.medium_threshold})",
            "medium_range": f"[{self.medium_threshold}, {self.high_threshold})",
            "high_range": f"[{self.high_threshold}, 100]",
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RiskBandConfig":
        """Reconstruct and validate RiskBandConfig from artifact metadata."""
        if not isinstance(payload, dict):
            raise ValueError("risk_bands metadata must be a dictionary.")
        if "medium_threshold" not in payload or "high_threshold" not in payload:
            raise ValueError(
                "risk_bands metadata must include 'medium_threshold' and 'high_threshold'."
            )
        return cls(
            medium_threshold=payload["medium_threshold"],
            high_threshold=payload["high_threshold"],
        )


def normalize_supervised_scores(raw_rf_scores: Any) -> np.ndarray:
    """Linearly rescale uncalibrated Day 3 RF scores from [0, 1] to [0, 100]."""
    validated = validate_score_array(raw_rf_scores)
    return np.clip(validated * 100.0, 0.0, 100.0)


def compute_combined_risk_score(
    supervised_scores: Any,
    anomaly_scores: Any,
    *,
    weights: RiskWeights | None = None,
) -> np.ndarray:
    """Blend 0–100 supervised and anomaly signals into a composite triage index (0–100)."""
    effective_weights = RiskWeights() if weights is None else weights
    sup = _validate_score_0_100(supervised_scores, field_name="supervised_scores")
    anom = _validate_score_0_100(anomaly_scores, field_name="anomaly_scores")
    if len(sup) != len(anom):
        raise ValueError("supervised_scores and anomaly_scores must have equal length.")
    combined = (
        effective_weights.supervised_weight * sup + effective_weights.anomaly_weight * anom
    )
    return np.clip(combined, 0.0, 100.0)


def assign_risk_band(risk_score: float, bands: RiskBandConfig | None = None) -> str:
    """Map a single 0–100 triage score into Low, Medium, or High."""
    effective_bands = RiskBandConfig() if bands is None else bands
    score = _validate_finite_scalar(risk_score, field_name="risk_score")
    if score < 0.0 or score > 100.0:
        raise ValueError(f"risk_score must lie within [0, 100]; got {score}.")
    if score >= effective_bands.high_threshold:
        return "High"
    if score >= effective_bands.medium_threshold:
        return "Medium"
    return "Low"


def get_human_review_recommendation(risk_band: str) -> str:
    """Return the human-review-only guidance for a given risk band."""
    if risk_band not in _HUMAN_REVIEW_RECOMMENDATIONS:
        raise ValueError(
            f"Invalid risk_band {risk_band!r}; expected one of {VALID_RISK_BANDS}."
        )
    return _HUMAN_REVIEW_RECOMMENDATIONS[risk_band]


def _append_signal_reasons(
    reasons: list[dict[str, Any]],
    *,
    raw_rf_score: float,
    supervised_score: float,
    anomaly_score: float,
    rf_threshold: float,
) -> None:
    """Append model-output reason codes without calling any score a probability."""
    if supervised_score >= DEFAULT_SUPERVISED_HIGH_SCORE:
        reasons.append(
            {
                "code": "SUPERVISED_HIGH_SCORE",
                "category": "supervised_signal",
                "severity": "high",
                "summary": (
                    f"Random Forest uncalibrated triage signal is strongly elevated "
                    f"({supervised_score:.1f}/100 >= {DEFAULT_SUPERVISED_HIGH_SCORE:.0f})."
                ),
                "evidence": {
                    "raw_rf_score": round(float(raw_rf_score), 6),
                    "supervised_score": round(float(supervised_score), 2),
                    "rf_threshold": round(float(rf_threshold), 6),
                },
            }
        )
    elif raw_rf_score >= rf_threshold:
        reasons.append(
            {
                "code": "SUPERVISED_ABOVE_THRESHOLD",
                "category": "supervised_signal",
                "severity": "elevated",
                "summary": (
                    f"Random Forest uncalibrated score ({raw_rf_score:.3f}) meets or exceeds "
                    f"the Day 3 validation-selected threshold ({rf_threshold:.2f})."
                ),
                "evidence": {
                    "raw_rf_score": round(float(raw_rf_score), 6),
                    "supervised_score": round(float(supervised_score), 2),
                    "rf_threshold": round(float(rf_threshold), 6),
                },
            }
        )
    elif supervised_score >= DEFAULT_SUPERVISED_ELEVATED_SCORE:
        reasons.append(
            {
                "code": "SUPERVISED_ELEVATED_SCORE",
                "category": "supervised_signal",
                "severity": "info",
                "summary": (
                    f"Random Forest uncalibrated signal ({supervised_score:.1f}/100) is "
                    "moderately elevated below the Day 3 threshold."
                ),
                "evidence": {
                    "raw_rf_score": round(float(raw_rf_score), 6),
                    "supervised_score": round(float(supervised_score), 2),
                    "rf_threshold": round(float(rf_threshold), 6),
                },
            }
        )

    if anomaly_score >= DEFAULT_ANOMALY_HIGH_SCORE:
        reasons.append(
            {
                "code": "ANOMALY_HIGH_SCORE",
                "category": "anomaly_signal",
                "severity": "high",
                "summary": (
                    f"Isolation Forest anomaly index is in the upper tail "
                    f"({anomaly_score:.1f}/100 >= {DEFAULT_ANOMALY_HIGH_SCORE:.0f}) relative "
                    "to legitimate training transactions."
                ),
                "evidence": {"anomaly_score": round(float(anomaly_score), 2)},
            }
        )
    elif anomaly_score >= DEFAULT_ANOMALY_ELEVATED_SCORE:
        reasons.append(
            {
                "code": "ANOMALY_ELEVATED_SCORE",
                "category": "anomaly_signal",
                "severity": "elevated",
                "summary": (
                    f"Isolation Forest anomaly index is elevated ({anomaly_score:.1f}/100) "
                    "relative to legitimate training transactions."
                ),
                "evidence": {"anomaly_score": round(float(anomaly_score), 2)},
            }
        )

    if anomaly_score >= 80.0 and raw_rf_score < rf_threshold:
        reasons.append(
            {
                "code": "SIGNAL_DISAGREEMENT_ANOMALY_ONLY",
                "category": "signal_alignment",
                "severity": "elevated",
                "summary": (
                    "High Isolation Forest anomaly index without a Day 3 RF threshold breach; "
                    "manual review recommended for potentially unfamiliar patterns."
                ),
                "evidence": {
                    "supervised_score": round(float(supervised_score), 2),
                    "anomaly_score": round(float(anomaly_score), 2),
                },
            }
        )
    elif raw_rf_score >= rf_threshold and anomaly_score < 50.0:
        reasons.append(
            {
                "code": "SIGNAL_DISAGREEMENT_SUPERVISED_ONLY",
                "category": "signal_alignment",
                "severity": "info",
                "summary": (
                    "Random Forest score breaches threshold while the Isolation Forest anomaly "
                    "index remains low-to-moderate."
                ),
                "evidence": {
                    "supervised_score": round(float(supervised_score), 2),
                    "anomaly_score": round(float(anomaly_score), 2),
                },
            }
        )


def _find_pca_outliers(
    row: pd.Series,
    feature_stats: FeatureReferenceStats,
    *,
    z_threshold: float,
) -> list[dict[str, Any]]:
    """Identify top anonymized PCA components deviating strongly from train-legitimate stats."""
    outliers: list[dict[str, Any]] = []
    for col in ULB_PCA_COLUMNS:
        std = feature_stats.pca_std.get(col, 0.0)
        if std <= 0.0:
            continue
        val = float(row[col])
        mean = feature_stats.pca_mean[col]
        z_score = (val - mean) / std
        if abs(z_score) >= z_threshold:
            outliers.append(
                {
                    "feature": col,
                    "observed_value": round(val, 4),
                    "z_score_vs_train_legit": round(float(z_score), 2),
                }
            )
    outliers.sort(key=lambda item: abs(item["z_score_vs_train_legit"]), reverse=True)
    return outliers[:MAX_REPORTED_PCA_OUTLIERS]


def generate_reason_codes(
    row: pd.Series,
    *,
    raw_rf_score: float,
    supervised_score: float,
    anomaly_score: float,
    rf_threshold: float,
    feature_stats: FeatureReferenceStats,
    pca_z_threshold: float = DEFAULT_PCA_Z_THRESHOLD,
) -> list[dict[str, Any]]:
    """Generate explainable reason codes grounded strictly in features and model outputs."""
    reasons: list[dict[str, Any]] = []
    _append_signal_reasons(
        reasons,
        raw_rf_score=raw_rf_score,
        supervised_score=supervised_score,
        anomaly_score=anomaly_score,
        rf_threshold=rf_threshold,
    )

    amount = float(row["Amount"])
    if amount == 0.0:
        reasons.append(
            {
                "code": "AMOUNT_ZERO",
                "category": "feature_distribution",
                "severity": "info",
                "summary": (
                    "Observed Amount is 0.0 (present in both legitimate and fraud ULB records)."
                ),
                "evidence": {"amount": 0.0},
            }
        )
    elif amount > feature_stats.amount_p99:
        reasons.append(
            {
                "code": "AMOUNT_HIGH_TAIL",
                "category": "feature_distribution",
                "severity": "elevated",
                "summary": (
                    f"Observed Amount ({amount:.2f}) exceeds the 99th percentile of legitimate "
                    f"training transactions ({feature_stats.amount_p99:.2f}; no currency assumed)."
                ),
                "evidence": {
                    "amount": round(amount, 2),
                    "train_legit_p99": round(feature_stats.amount_p99, 2),
                    "train_legit_median": round(feature_stats.amount_median, 2),
                },
            }
        )

    pca_outliers = _find_pca_outliers(row, feature_stats, z_threshold=pca_z_threshold)
    if pca_outliers:
        names = ", ".join(item["feature"] for item in pca_outliers)
        reasons.append(
            {
                "code": "PCA_OUTLIER_COMPONENTS",
                "category": "feature_distribution",
                "severity": "elevated",
                "summary": (
                    f"Anonymized PCA component(s) {names} deviate strongly "
                    f"(|z| >= {pca_z_threshold:.1f}) from the legitimate training distribution "
                    "(no real-world meaning assigned)."
                ),
                "evidence": {"components": pca_outliers},
            }
        )

    if not reasons:
        reasons.append(
            {
                "code": "BASELINE_NO_ELEVATED_SIGNALS",
                "category": "baseline",
                "severity": "info",
                "summary": (
                    "No elevated supervised, anomaly, Amount tail, or anonymized PCA outlier "
                    "signals observed relative to legitimate training transactions."
                ),
                "evidence": {},
            }
        )

    return reasons


def score_transactions_with_risk_engine(
    df: pd.DataFrame,
    original_row_ids: np.ndarray,
    raw_rf_scores: Any,
    raw_anomaly_scores: Any,
    *,
    normalizer: AnomalyNormalizer,
    feature_stats: FeatureReferenceStats,
    rf_threshold: float,
    weights: RiskWeights | None = None,
    bands: RiskBandConfig | None = None,
    include_reason_codes: bool = True,
) -> pd.DataFrame:
    """Produce a schema-consistent risk-assessment DataFrame preserving original_row_id."""
    x_df = validate_feature_matrix(df)
    validated_rf_threshold = validate_threshold(rf_threshold)
    row_ids = np.asarray(original_row_ids)
    if row_ids.ndim != 1 or len(row_ids) != len(x_df):
        raise ValueError("original_row_ids must be a 1-D array matching df length.")

    raw_rf = validate_score_array(raw_rf_scores)
    supervised_scores = normalize_supervised_scores(raw_rf)
    raw_anom = validate_raw_anomaly_scores(raw_anomaly_scores)
    anomaly_scores = normalize_anomaly_scores(raw_anom, normalizer)
    if len(raw_rf) != len(x_df) or len(anomaly_scores) != len(x_df):
        raise ValueError("Score arrays must match df length.")

    effective_weights = RiskWeights() if weights is None else weights
    effective_bands = RiskBandConfig() if bands is None else bands
    risk_scores = compute_combined_risk_score(
        supervised_scores, anomaly_scores, weights=effective_weights
    )
    rounded_risk_scores = np.round(risk_scores, 6)

    risk_bands = [assign_risk_band(float(s), effective_bands) for s in rounded_risk_scores]
    recommendations = [get_human_review_recommendation(b) for b in risk_bands]
    times = x_df["Time"].to_numpy(dtype=np.float64, copy=False)
    outside_time = (times < feature_stats.time_min) | (times > feature_stats.time_max)

    reason_col: list[list[dict[str, Any]]]
    if include_reason_codes:
        reason_col = [
            generate_reason_codes(
                x_df.iloc[i],
                raw_rf_score=float(raw_rf[i]),
                supervised_score=float(supervised_scores[i]),
                anomaly_score=float(anomaly_scores[i]),
                rf_threshold=validated_rf_threshold,
                feature_stats=feature_stats,
            )
            for i in range(len(x_df))
        ]
    else:
        reason_col = [[] for _ in range(len(x_df))]

    return pd.DataFrame(
        {
            "original_row_id": row_ids.astype(np.int64, copy=True),
            "raw_rf_score": raw_rf.astype(np.float64, copy=True),
            "supervised_score": np.round(supervised_scores, 6),
            "raw_anomaly_score": raw_anom.astype(np.float64, copy=True),
            "anomaly_score": np.round(anomaly_scores, 6),
            "risk_score": rounded_risk_scores,
            "risk_band": risk_bands,
            "human_review_recommendation": recommendations,
            "outside_train_time_range": outside_time.astype(bool),
            "reason_codes": reason_col,
            "is_calibrated_probability": False,
            "score_type": COMPOSITE_SCORE_TYPE,
        }
    )
