"""Dashboard summary endpoint aggregating persisted SQLite risk assessments."""

from fastapi import APIRouter, Request

from creditguard.api.routes.health import DISCLAIMER
from creditguard.api.schemas import DashboardSummaryResponse, ReasonCodeCount
from creditguard.api.services import LoadedRiskEngineService
from creditguard.db import TransactionRepository

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get(
    "/summary",
    response_model=DashboardSummaryResponse,
    summary="Persisted risk triage dashboard summary",
)
def get_dashboard_summary(request: Request) -> DashboardSummaryResponse:
    """Aggregate band counts, score summaries, and top reason codes from SQLite."""
    repository: TransactionRepository = request.app.state.repository
    summary = repository.get_dashboard_summary()

    service: LoadedRiskEngineService | None = getattr(
        request.app.state, "risk_engine_service", None
    )
    active_versions = (
        {
            "supervised_model_version": service.supervised_model_version,
            "anomaly_model_version": service.anomaly_model_version,
            "risk_engine_version": service.risk_engine_version,
        }
        if service is not None
        else None
    )

    return DashboardSummaryResponse(
        total_transactions=summary["total_transactions"],
        total_assessments=summary["total_assessments"],
        band_counts=summary["band_counts"],
        average_risk_score=summary["average_risk_score"],
        max_risk_score=summary["max_risk_score"],
        average_supervised_score=summary["average_supervised_score"],
        average_anomaly_score=summary["average_anomaly_score"],
        outside_train_time_range_count=summary["outside_train_time_range_count"],
        top_reason_codes=[ReasonCodeCount(**item) for item in summary["top_reason_codes"]],
        latest_scored_at=summary["latest_scored_at"],
        active_model_loaded=service is not None,
        active_model_versions=active_versions,
        is_calibrated_probability=False,
        disclaimer=DISCLAIMER,
    )
