"""FastAPI application factory for CreditGuard."""

import logging
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from creditguard import __version__
from creditguard.api.routes.health import DISCLAIMER
from creditguard.api.routes.health import router as health_router
from creditguard.api.schemas import ErrorResponse, ServiceInfoResponse
from creditguard.config import Settings, get_settings

logger = logging.getLogger("creditguard.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    active_settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, active_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    application = FastAPI(
        title="CreditGuard API",
        description=(
            "Independent ML-powered transaction risk intelligence POC. "
            "Human-review triage only — does not approve, decline, or block payments."
        ),
        version=__version__,
    )
    application.state.settings = active_settings
    application.state.active_model_loaded = False

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @application.middleware("http")
    async def attach_request_id(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "method=%s path=%s status=%s request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            request_id,
        )
        return response

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled error request_id=%s error_type=%s",
            request_id,
            type(exc).__name__,
        )
        payload = ErrorResponse(
            error="internal_server_error",
            detail="An unexpected server error occurred. Please check server logs.",
            request_id=request_id,
        )
        headers = {"X-Request-ID": request_id} if request_id else None
        return JSONResponse(status_code=500, content=payload.model_dump(), headers=headers)

    @application.get("/", response_model=ServiceInfoResponse, tags=["meta"])
    def read_root() -> ServiceInfoResponse:
        return ServiceInfoResponse(
            service="creditguard",
            version=__version__,
            description="Independent transaction risk intelligence POC API",
            docs_url="/docs",
            health_url="/api/v1/health",
            disclaimer=DISCLAIMER,
        )

    application.include_router(health_router, prefix="/api/v1")
    return application


app = create_app()
