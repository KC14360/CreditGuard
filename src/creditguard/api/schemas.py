"""Pydantic response schemas for CreditGuard API endpoints."""

from pydantic import BaseModel, ConfigDict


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


class ErrorResponse(BaseModel):
    """Sanitized error payload that never exposes internal stack traces."""

    model_config = ConfigDict(extra="forbid")

    error: str
    detail: str
    request_id: str | None = None
