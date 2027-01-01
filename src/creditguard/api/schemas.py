"""Pydantic v2 request and response schemas for CreditGuard API endpoints."""

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

MAX_BATCH_SIZE = 500


def _validate_finite_json_number(value: Any) -> float:
    """Accept only finite JSON ints/floats; reject booleans, strings, None, NaN, and Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Must be a finite numeric value (booleans and strings rejected).")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Numeric value overflows float range.") from exc
    if not math.isfinite(result):
        raise ValueError("Must be finite (NaN and Infinity are not allowed).")
    return result


StrictFiniteFloat = Annotated[float, BeforeValidator(_validate_finite_json_number)]


class TransactionFeatures(BaseModel):
    """Exact 30-feature ULB benchmark input schema (no Class, no PII/PAN/CVV)."""

    model_config = ConfigDict(extra="forbid")

    Time: StrictFiniteFloat = Field(..., ge=0.0, allow_inf_nan=False)
    V1: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V2: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V3: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V4: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V5: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V6: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V7: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V8: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V9: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V10: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V11: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V12: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V13: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V14: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V15: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V16: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V17: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V18: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V19: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V20: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V21: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V22: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V23: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V24: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V25: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V26: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V27: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    V28: StrictFiniteFloat = Field(..., allow_inf_nan=False)
    Amount: StrictFiniteFloat = Field(..., ge=0.0, allow_inf_nan=False)


class ScoreTransactionRequest(BaseModel):
    """Request payload for POST /api/v1/transactions/score."""

    model_config = ConfigDict(extra="forbid")

    features: TransactionFeatures
    external_ref: str | None = Field(default=None, max_length=128)


class BatchScoreRequest(BaseModel):
    """Request payload for POST /api/v1/transactions/score/batch."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[ScoreTransactionRequest] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )


class ReasonCodeResponse(BaseModel):
    """Structured explainable reason code grounded in features and model outputs."""

    model_config = ConfigDict(extra="forbid")

    code: str
    category: str
    severity: str
    summary: str
    evidence: dict[str, Any]


class TransactionAssessmentResponse(BaseModel):
    """Summary risk-assessment response for scored/listed transactions."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: int
    assessment_id: int
    external_ref: str | None
    source: str
    feature_time: float
    amount: float
    created_at: str
    raw_rf_score: float
    supervised_score: float
    raw_anomaly_score: float
    anomaly_score: float
    risk_score: float
    risk_band: Literal["Low", "Medium", "High"]
    human_review_recommendation: str
    outside_train_time_range: bool
    reason_codes: list[ReasonCodeResponse]
    supervised_model_version: str
    anomaly_model_version: str
    risk_engine_version: str
    supervised_weight: float
    anomaly_weight: float
    medium_threshold: float
    high_threshold: float
    is_calibrated_probability: bool
    score_type: str
    scored_at: str
    request_id: str | None


class TransactionDetailResponse(TransactionAssessmentResponse):
    """Detailed transaction response including all 30 persisted ULB features."""

    features: dict[str, float]


class BatchScoreResponse(BaseModel):
    """Response payload for POST /api/v1/transactions/score/batch."""

    model_config = ConfigDict(extra="forbid")

    count: int
    band_counts: dict[str, int]
    items: list[TransactionAssessmentResponse]
    disclaimer: str


class PaginatedTransactionsResponse(BaseModel):
    """Response payload for GET /api/v1/transactions."""

    model_config = ConfigDict(extra="forbid")

    total: int
    limit: int
    offset: int
    items: list[TransactionAssessmentResponse]


class ReasonCodeCount(BaseModel):
    """Aggregated occurrence count for one reason code."""

    model_config = ConfigDict(extra="forbid")

    code: str
    count: int


class DashboardSummaryResponse(BaseModel):
    """Response payload for GET /api/v1/dashboard/summary."""

    model_config = ConfigDict(extra="forbid")

    total_transactions: int
    total_assessments: int
    band_counts: dict[str, int]
    average_risk_score: float | None
    max_risk_score: float | None
    average_supervised_score: float | None
    average_anomaly_score: float | None
    outside_train_time_range_count: int
    top_reason_codes: list[ReasonCodeCount]
    latest_scored_at: str | None
    active_model_loaded: bool
    active_model_versions: dict[str, str] | None
    is_calibrated_probability: bool
    disclaimer: str


class ModelInfoResponse(BaseModel):
    """Response payload for GET /api/v1/model/info."""

    model_config = ConfigDict(extra="forbid")

    supervised_model: dict[str, Any]
    anomaly_model: dict[str, Any]
    risk_engine: dict[str, Any]
    loaded_at_utc: str
    disclaimer: str


class HealthResponse(BaseModel):
    """Response payload for GET /api/v1/health."""

    model_config = ConfigDict(extra="forbid")

    service: str
    status: str
    version: str
    environment: str
    timestamp: str
    dataset_present: bool
    dataset_path: str
    database_present: bool
    active_model_loaded: bool
    disclaimer: str


class ServiceInfoResponse(BaseModel):
    """Response payload for GET /."""

    model_config = ConfigDict(extra="forbid")

    service: str
    version: str
    description: str
    docs_url: str
    health_url: str
    disclaimer: str


class ValidationIssue(BaseModel):
    """Sanitized validation error entry (never echoes raw input payloads)."""

    model_config = ConfigDict(extra="forbid")

    field: str
    message: str


class ErrorResponse(BaseModel):
    """Sanitized error payload that never exposes internal stack traces."""

    model_config = ConfigDict(extra="forbid")

    error: str
    detail: str
    request_id: str | None = None
    errors: list[ValidationIssue] | None = None
