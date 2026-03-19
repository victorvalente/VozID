"""FastAPI route definitions for the VozID platform.

Endpoints
---------
* ``POST /enroll``              — Register a voice (extract embedding).
* ``POST /verify``              — 1:1 speaker verification (± liveness).
* ``POST /liveness/challenge``  — Generate a liveness challenge token.
* ``POST /audit``               — Seal arbitrary evidence into a signed receipt.
* ``GET  /health``              — Service health & model readiness probe.

Design principles
-----------------
* **Stateless** — no server-side session; the caller persists embeddings
  and receipts.  This keeps the API horizontally scalable.
* **Fail-fast with structured errors** — every domain exception is caught
  by a global handler and mapped to the appropriate HTTP status code +
  a machine-readable ``ErrorResponse``.
* **In-memory processing** — uploaded audio is read into ``bytes`` and
  never touches the filesystem (LGPD/GDPR).
"""

from __future__ import annotations

import base64
import json
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from vozid.api.dependencies import ServiceContainer, get_services
from vozid.api.schemas import (
    AuditReceiptResponse,
    AuditRequest,
    ChallengeResponse,
    EnrollResponse,
    ErrorResponse,
    HealthResponse,
    LivenessResultResponse,
    ModelsStatus,
    ProtectedTemplateResponse,
    VerifyResponse,
)
from vozid.common.exceptions import (
    AudioFormatError,
    AudioLoadError,
    AudioTooShortError,
    CaptureAttestationError,
    CaptureIntegrityError,
    EmbeddingExtractionError,
    IntegrityError,
    LivenessCheckError,
    ProfileError,
    SigningError,
    SpoofDetectedError,
    TranscriptionError,
    VADError,
    VozIDError,
)
from vozid.common.logging import get_logger

logger = get_logger(__name__)

Services = Annotated[ServiceContainer, Depends(get_services)]

router = APIRouter()

# ---------------------------------------------------------------------------
# HTTP status mapping for domain exceptions
# ---------------------------------------------------------------------------

_EXCEPTION_STATUS: dict[type[VozIDError], int] = {
    AudioLoadError: 400,
    AudioFormatError: 400,
    AudioTooShortError: 422,
    VADError: 422,
    EmbeddingExtractionError: 500,
    LivenessCheckError: 401,
    TranscriptionError: 500,
    IntegrityError: 400,
    SigningError: 500,
    SpoofDetectedError: 403,
    CaptureAttestationError: 403,
    CaptureIntegrityError: 400,
    ProfileError: 400,
}


# ---------------------------------------------------------------------------
# Exception handler (registered in the app factory)
# ---------------------------------------------------------------------------


async def vozid_exception_handler(
    _request: Request,
    exc: VozIDError,
) -> JSONResponse:
    """Map ``VozIDError`` subtypes to structured JSON error responses."""
    status_code = _EXCEPTION_STATUS.get(type(exc), 500)
    body = ErrorResponse(
        code=exc.code,
        message=str(exc),
        detail=exc.detail,
    )

    logger.warning(
        "api.error",
        code=exc.code,
        status=status_code,
        message=str(exc),
    )

    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(exclude_none=True),
    )


# ---------------------------------------------------------------------------
# POST /enroll
# ---------------------------------------------------------------------------


@router.post(
    "/enroll",
    response_model=EnrollResponse,
    status_code=200,
    summary="Enroll a speaker voice",
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
async def enroll(
    audio: UploadFile,
    services: Services,
    user_secret: Annotated[
        str | None,
        Form(description="Base64-encoded user secret for template protection (optional)."),
    ] = None,
) -> EnrollResponse:
    """Process an audio upload and extract a speaker embedding.

    The client is responsible for persisting the returned embedding
    (e.g. in a vector database) for later verification.

    When template protection is enabled, a ``protected_template`` is
    returned instead of the raw ``embedding``.
    """
    raw_bytes = await audio.read()

    processed = services.dsp.process(raw_bytes)
    embedding = services.encoder.extract_embedding(processed)

    protected_template_response: ProtectedTemplateResponse | None = None
    embedding_list: list[float] | None = embedding.to_list()

    # Template protection
    if services.template_protector is not None and user_secret is not None:
        secret_bytes = base64.b64decode(user_secret)
        template = services.template_protector.protect(embedding, secret_bytes)
        template_dict = template.to_dict()
        protected_template_response = ProtectedTemplateResponse(**template_dict)
        embedding_list = None  # Don't return raw embedding when protection is on

    receipt = services.security.build_audit_receipt(
        audio_sha256=processed.sha256_hex,
        event="ENROLL",
        evidence={
            "embedding_dim": embedding.embedding_dim,
            "model_source": embedding.model_source,
            "duration_sec": round(processed.duration_sec, 3),
            "speech_ratio": round(processed.speech_ratio, 3),
            "template_protected": protected_template_response is not None,
        },
    )

    return EnrollResponse(
        audio_sha256=processed.sha256_hex,
        embedding=embedding_list,
        embedding_dim=embedding.embedding_dim,
        model_source=embedding.model_source,
        duration_sec=round(processed.duration_sec, 3),
        speech_ratio=round(processed.speech_ratio, 3),
        receipt=_receipt_to_response(receipt),
        protected_template=protected_template_response,
    )


# ---------------------------------------------------------------------------
# POST /verify
# ---------------------------------------------------------------------------


@router.post(
    "/verify",
    response_model=VerifyResponse,
    status_code=200,
    summary="Verify a speaker (1:1) with optional liveness",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
async def verify(
    audio: UploadFile,
    enrollment_embedding: Annotated[
        str,
        Form(
            description=(
                "JSON-encoded list of floats — the enrollment x-vector. "
                "Or JSON-encoded ProtectedTemplate dict when template protection is on. "
                "Example: '[0.012, -0.034, ...]'"
            ),
        ),
    ],
    services: Services,
    liveness_token: Annotated[
        str | None,
        Form(description="Opaque liveness challenge token (optional)."),
    ] = None,
    user_secret: Annotated[
        str | None,
        Form(description="Base64-encoded user secret for template protection (optional)."),
    ] = None,
    attestation_token: Annotated[
        str | None,
        Form(description="Device attestation token (optional)."),
    ] = None,
    attestation_platform: Annotated[
        str | None,
        Form(description="Attestation platform: APPLE_APP_ATTEST, GOOGLE_PLAY_INTEGRITY, WEBAUTHN."),
    ] = None,
) -> VerifyResponse:
    """Compare a probe audio sample against an enrollment embedding.

    Uses the orchestrator to sequence all enabled subsystems
    (capture security, anti-spoofing, biometrics, liveness).
    """
    raw_bytes = await audio.read()

    # Validate enrollment embedding JSON
    try:
        json.loads(enrollment_embedding)
    except json.JSONDecodeError as exc:
        return JSONResponse(  # type: ignore[return-value]
            status_code=400,
            content=ErrorResponse(
                code="INVALID_EMBEDDING",
                message="enrollment_embedding must be valid JSON.",
                detail=str(exc),
            ).model_dump(exclude_none=True),
        )

    secret_bytes = base64.b64decode(user_secret) if user_secret else None

    outcome = services.orchestrator.run_verification(
        raw_bytes=raw_bytes,
        enrollment_data=enrollment_embedding,
        liveness_token=liveness_token,
        user_secret=secret_bytes,
        attestation_token=attestation_token,
        attestation_platform=attestation_platform,
    )

    # Build liveness response if applicable
    liveness_response = _build_liveness_response(outcome, services, raw_bytes, liveness_token)

    return VerifyResponse(
        audio_sha256=outcome.audio_sha256,
        score=outcome.biometric_score,
        raw_score=round(outcome.biometric_raw_score, 6),
        decision=outcome.overall_decision,
        threshold=outcome.biometric_threshold,
        liveness=liveness_response,
        receipt=_receipt_to_response(outcome.receipt) if outcome.receipt else None,
        profile=outcome.profile_name,
    )


def _build_liveness_response(
    outcome: object,
    services: ServiceContainer,
    raw_bytes: bytes,
    liveness_token: str | None,
) -> LivenessResultResponse | None:
    """Extract liveness details from the orchestrator outcome."""
    from vozid.core.orchestrator import VerificationOutcome

    assert isinstance(outcome, VerificationOutcome)

    if outcome.liveness_outcome is None or outcome.liveness_outcome == "MISSING":
        return None

    # Find the liveness subsystem result
    for sr in outcome.subsystem_results:
        if sr.subsystem == "liveness":
            return LivenessResultResponse(
                outcome=outcome.liveness_outcome,
                match_ratio=sr.detail.get("liveness_match_ratio", 0.0),
                threshold=sr.detail.get("threshold", 0.0),
                transcription=sr.detail.get("transcription", ""),
                expected_text=sr.detail.get("expected_text", ""),
            )

    return None


# ---------------------------------------------------------------------------
# POST /liveness/challenge
# ---------------------------------------------------------------------------


@router.post(
    "/liveness/challenge",
    response_model=ChallengeResponse,
    status_code=201,
    summary="Generate a liveness challenge",
)
async def liveness_challenge(
    services: Services,
) -> ChallengeResponse:
    """Generate a random challenge phrase and a signed token.

    The client must display ``display_text`` to the user, record their
    spoken response, and include ``token`` in the subsequent ``/verify``
    request.
    """
    challenge = services.liveness.generate_challenge()

    return ChallengeResponse(
        display_text=challenge.display_text,
        token=challenge.token,
        challenge_type=challenge.challenge_type.value,
        expires_at=challenge.expires_at,
    )


# ---------------------------------------------------------------------------
# POST /audit
# ---------------------------------------------------------------------------


@router.post(
    "/audit",
    response_model=AuditReceiptResponse,
    status_code=201,
    summary="Generate a signed audit receipt",
    responses={400: {"model": ErrorResponse}},
)
async def audit(
    body: AuditRequest,
    services: Services,
) -> AuditReceiptResponse:
    """Seal arbitrary evidence into a signed, tamper-proof audit receipt.

    The receipt includes a SHA-256 payload hash and (if a signing key is
    configured) a digital signature.
    """
    receipt = services.security.build_audit_receipt(
        audio_sha256=body.audio_sha256,
        event=body.event,
        evidence=body.evidence,  # type: ignore[arg-type]
    )

    return _receipt_to_response(receipt)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=200,
    summary="Health and readiness check",
)
async def health(
    services: Services,
) -> HealthResponse:
    """Report service health and ML-model readiness."""
    from vozid import __version__

    return HealthResponse(
        status="ok",
        version=__version__,
        models=ModelsStatus(
            ecapa_tdnn=services.encoder.is_loaded,
            whisper=services.liveness.is_loaded,
        ),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _receipt_to_response(
    receipt: object,
) -> AuditReceiptResponse:
    """Convert an ``AuditReceipt`` dataclass into its API response model."""
    from vozid.core.security import AuditReceipt

    assert isinstance(receipt, AuditReceipt)
    d = receipt.to_dict()
    return AuditReceiptResponse(**d)


# ---------------------------------------------------------------------------
# App factory helper
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance.

    This is the entry-point for ``uvicorn vozid.api.routes:create_app
    --factory``.
    """
    from config.settings import get_settings

    settings = get_settings()

    app = FastAPI(
        title="VozID",
        description="B2B Voice Authentication & Forensic Integrity Platform",
        version="0.1.0",
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
    )

    app.include_router(router, prefix="/api/v1")
    app.add_exception_handler(VozIDError, vozid_exception_handler)  # type: ignore[arg-type]

    return app
