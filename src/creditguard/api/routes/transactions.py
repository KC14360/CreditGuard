"""Transaction scoring and persisted investigation lookup endpoints."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request, status

from creditguard.api.routes.health import DISCLAIMER
from creditguard.api.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    PaginatedTransactionsResponse,
    ReasonCodeResponse,
    ScoreTransactionRequest,
    TransactionAssessmentResponse,
    TransactionDetailResponse,
)
from creditguard.api.services import LoadedRiskEngineService, ModelUnavailableError
from creditguard.db import PersistedAssessment, TransactionRepository
from creditguard.ml.risk_engine import VALID_RISK_BANDS

router = APIRouter(prefix="/transactions", tags=["transactions"])


def _get_service(request: Request) -> LoadedRiskEngineService:
    service: LoadedRiskEngineService | None = getattr(
        request.app.state, "risk_engine_service", None
    )
    if service is None:
        raise ModelUnavailableError("ML model artifacts are not loaded or failed validation.")
    return service


def _get_repository(request: Request) -> TransactionRepository:
    return request.app.state.repository


def _to_assessment_response(record: PersistedAssessment) -> TransactionAssessmentResponse:
    return TransactionAssessmentResponse(
        transaction_id=record.transaction_id,
        assessment_id=record.assessment_id,
        external_ref=record.external_ref,
        source=record.source,
        feature_time=record.feature_time,
        amount=record.amount,
        created_at=record.created_at,
        raw_rf_score=record.raw_rf_score,
        supervised_score=record.supervised_score,
        raw_anomaly_score=record.raw_anomaly_score,
        anomaly_score=record.anomaly_score,
        risk_score=record.risk_score,
        risk_band=record.risk_band,  # type: ignore[arg-type]
        human_review_recommendation=record.human_review_recommendation,
        outside_train_time_range=record.outside_train_time_range,
        reason_codes=[ReasonCodeResponse(**code) for code in record.reason_codes],
        supervised_model_version=record.supervised_model_version,
        anomaly_model_version=record.anomaly_model_version,
        risk_engine_version=record.risk_engine_version,
        supervised_weight=record.supervised_weight,
        anomaly_weight=record.anomaly_weight,
        medium_threshold=record.medium_threshold,
        high_threshold=record.high_threshold,
        is_calibrated_probability=record.is_calibrated_probability,
        score_type=record.score_type,
        scored_at=record.scored_at,
        request_id=record.request_id,
    )


def _to_detail_response(record: PersistedAssessment) -> TransactionDetailResponse:
    base = _to_assessment_response(record)
    return TransactionDetailResponse(**base.model_dump(), features=record.features)


@router.post(
    "/score",
    response_model=TransactionDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Score and persist a single transaction",
)
def score_transaction(
    payload: ScoreTransactionRequest,
    request: Request,
) -> TransactionDetailResponse:
    """Score one 30-feature ULB transaction using Day 3/4 artifacts and persist in SQLite."""
    service = _get_service(request)
    repository = _get_repository(request)
    request_id = getattr(request.state, "request_id", None)

    scored = service.score_records(
        [
            {
                "features": payload.features.model_dump(),
                "external_ref": payload.external_ref,
            }
        ],
        source="api_single",
        request_id=request_id,
    )
    persisted = repository.save_scored_transaction(scored[0])
    return _to_detail_response(persisted)


@router.post(
    "/score/batch",
    response_model=BatchScoreResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Score and persist a batch of transactions atomically",
)
def score_transactions_batch(
    payload: BatchScoreRequest,
    request: Request,
) -> BatchScoreResponse:
    """Score up to 500 transactions and persist all records in one atomic SQLite transaction."""
    service = _get_service(request)
    repository = _get_repository(request)
    request_id = getattr(request.state, "request_id", None)

    records = [
        {
            "features": tx.features.model_dump(),
            "external_ref": tx.external_ref,
        }
        for tx in payload.transactions
    ]
    scored = service.score_records(records, source="api_batch", request_id=request_id)
    persisted_list = repository.save_scored_batch(scored)

    band_counts = {band: 0 for band in VALID_RISK_BANDS}
    for item in persisted_list:
        band_counts[item.risk_band] = band_counts.get(item.risk_band, 0) + 1

    return BatchScoreResponse(
        count=len(persisted_list),
        band_counts=band_counts,
        items=[_to_assessment_response(item) for item in persisted_list],
        disclaimer=DISCLAIMER,
    )


@router.get(
    "",
    response_model=PaginatedTransactionsResponse,
    summary="List persisted scored transactions",
)
def list_transactions(
    request: Request,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    risk_band: Literal["Low", "Medium", "High"] | None = Query(default=None),
) -> PaginatedTransactionsResponse:
    """Return paginated persisted transactions ordered newest-first."""
    repository = _get_repository(request)
    items, total = repository.list_transactions(limit=limit, offset=offset, risk_band=risk_band)
    return PaginatedTransactionsResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[_to_assessment_response(item) for item in items],
    )


@router.get(
    "/{transaction_id}",
    response_model=TransactionDetailResponse,
    summary="Get one persisted transaction and risk assessment",
)
def get_transaction(
    request: Request,
    transaction_id: int = Path(..., ge=1),
) -> TransactionDetailResponse:
    """Return one persisted transaction with all 30 features and latest risk assessment."""
    repository = _get_repository(request)
    record = repository.get_transaction_detail(transaction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction {transaction_id} not found.",
        )
    return _to_detail_response(record)
