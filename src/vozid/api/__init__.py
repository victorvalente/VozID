"""FastAPI route definitions, DI wiring, and request/response schemas."""

from vozid.api.dependencies import ServiceContainer, get_services
from vozid.api.routes import create_app, router
from vozid.api.schemas import (
    AuditReceiptResponse,
    AuditRequest,
    ChallengeResponse,
    EnrollResponse,
    ErrorResponse,
    HealthResponse,
    LivenessResultResponse,
    ModelsStatus,
    VerifyRequest,
    VerifyResponse,
)

__all__ = [
    "AuditReceiptResponse",
    "AuditRequest",
    "ChallengeResponse",
    "EnrollResponse",
    "ErrorResponse",
    "HealthResponse",
    "LivenessResultResponse",
    "ModelsStatus",
    "ServiceContainer",
    "VerifyRequest",
    "VerifyResponse",
    "create_app",
    "get_services",
    "router",
]
