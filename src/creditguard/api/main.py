"""FastAPI application factory for CreditGuard."""

import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from creditguard import __version__
from creditguard.api.routes.dashboard import router as dashboard_router
from creditguard.api.routes.health import DISCLAIMER
from creditguard.api.routes.health import router as health_router
from creditguard.api.routes.model import router as model_router
from creditguard.api.routes.transactions import router as transactions_router
from creditguard.api.schemas import ErrorResponse, ServiceInfoResponse, ValidationIssue
from creditguard.api.services import ModelUnavailableError, load_risk_engine_service
from creditguard.config import Settings, get_settings
from creditguard.db import DatabaseError, TransactionRepository, initialize_database

logger = logging.getLogger("creditguard.api")


def _error_response(
    request: Request,
    *,
    status_code: int,
    error: str,
    detail: str,
    errors: list[ValidationIssue] | None = None,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    payload = ErrorResponse(
        error=error,
        detail=detail,
        request_id=request_id,
        errors=errors,
    )
    headers = {"X-Request-ID": request_id} if request_id else None
    return JSONResponse(status_code=status_code, content=payload.model_dump(), headers=headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    active_settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, active_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.startup_completed = True

        try:
            initialize_database(active_settings.db_path)
            application.state.database_ready = True
        except DatabaseError:
            application.state.database_ready = False
            logger.error("Failed to initialize SQLite database during startup.")

        try:
            service = load_risk_engine_service(active_settings)
            application.state.risk_engine_service = service
            application.state.active_model_loaded = True
        except Exception as exc:
            application.state.risk_engine_service = None
            application.state.active_model_loaded = False
            logger.error(
                "Failed to load ML artifacts during startup: error_type=%s",
                type(exc).__name__,
            )

        yield

    application = FastAPI(
        title="CreditGuard API",
        description=(
            "Independent ML-powered transaction risk intelligence POC. "
            "Human-review triage only — does not approve, decline, or block payments."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.state.settings = active_settings
    application.state.repository = TransactionRepository(active_settings.db_path)
    application.state.risk_engine_service = None
    application.state.active_model_loaded = False
    application.state.database_ready = False
    application.state.startup_completed = False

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

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        issues = [
            ValidationIssue(
                field=".".join(str(part) for part in err.get("loc", ())),
                message=str(err.get("msg", "Invalid value.")),
            )
            for err in exc.errors()
        ]
        return _error_response(
            request,
            status_code=422,
            error="validation_error",
            detail="Request failed schema validation.",
            errors=issues,
        )

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        return _error_response(
            request,
            status_code=exc.status_code,
            error=code,
            detail=str(exc.detail),
        )

    @application.exception_handler(ModelUnavailableError)
    async def model_unavailable_handler(
        request: Request,
        exc: ModelUnavailableError,
    ) -> JSONResponse:
        return _error_response(
            request,
            status_code=503,
            error="model_unavailable",
            detail=str(exc),
        )

    @application.exception_handler(DatabaseError)
    async def database_error_handler(request: Request, exc: DatabaseError) -> JSONResponse:
        logger.error(
            "Database error request_id=%s error_type=%s",
            getattr(request.state, "request_id", None),
            type(exc).__name__,
        )
        return _error_response(
            request,
            status_code=503,
            error="database_unavailable",
            detail="Database operation failed. Please check server logs.",
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled error request_id=%s error_type=%s",
            getattr(request.state, "request_id", None),
            type(exc).__name__,
        )
        return _error_response(
            request,
            status_code=500,
            error="internal_server_error",
            detail="An unexpected server error occurred. Please check server logs.",
        )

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
    application.include_router(model_router, prefix="/api/v1")
    application.include_router(transactions_router, prefix="/api/v1")
    application.include_router(dashboard_router, prefix="/api/v1")
    return application


app = create_app()
