"""Model metadata endpoint exposing loaded Day 3/4 versions, weights, and bands."""

from fastapi import APIRouter, Request

from creditguard.api.routes.health import DISCLAIMER
from creditguard.api.schemas import ModelInfoResponse
from creditguard.api.services import LoadedRiskEngineService, ModelUnavailableError

router = APIRouter(tags=["model"])


@router.get("/model/info", response_model=ModelInfoResponse, summary="Loaded ML model metadata")
def get_model_info(request: Request) -> ModelInfoResponse:
    """Return validated metadata for the loaded Day 3 RF and Day 4 Isolation Forest artifacts."""
    service: LoadedRiskEngineService | None = getattr(
        request.app.state, "risk_engine_service", None
    )
    if service is None:
        raise ModelUnavailableError("ML model artifacts are not loaded or failed validation.")
    info = service.model_info()
    return ModelInfoResponse(**info, disclaimer=DISCLAIMER)
