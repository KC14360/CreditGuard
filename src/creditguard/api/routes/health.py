"""Health and readiness endpoints for CreditGuard."""

from datetime import UTC, datetime

from fastapi import APIRouter, Request, Response, status

from creditguard import __version__
from creditguard.api.schemas import HealthResponse
from creditguard.config import Settings

router = APIRouter(tags=["health"])

DISCLAIMER = (
    "Independent POC. Not affiliated with Beast Insights. "
    "Investigation recommendations only — never blocks or approves payments."
)


@router.get("/health", response_model=HealthResponse, summary="Service health and local readiness")
def get_health(request: Request, response: Response) -> HealthResponse:
    """Return local service health and artifact availability without leaking secrets."""
    settings: Settings = request.app.state.settings
    model_loaded = bool(getattr(request.app.state, "active_model_loaded", False))
    startup_completed = bool(getattr(request.app.state, "startup_completed", False))
    db_ready = bool(getattr(request.app.state, "database_ready", False))
    is_healthy = not startup_completed or (model_loaded and db_ready)
    health_status = "ok" if is_healthy else "degraded"
    if not is_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        service="creditguard",
        status=health_status,
        version=__version__,
        environment=settings.env,
        timestamp=datetime.now(UTC).isoformat(),
        dataset_present=settings.ulb_dataset_path.is_file(),
        dataset_path=str(settings.ulb_dataset_path),
        database_present=settings.db_path.is_file(),
        active_model_loaded=model_loaded,
        disclaimer=DISCLAIMER,
    )
