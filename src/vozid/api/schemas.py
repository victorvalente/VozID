"""Pydantic request/response models for the VozID API.

Every response model uses ``model_config = {"from_attributes": True}`` so
it can be constructed directly from domain dataclass instances where field
names align.

Naming convention: ``<Entity><Action>`` — e.g. ``EnrollResponse``,
``VerifyRequest``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    """Standardised error envelope returned by all endpoints on failure."""

    code: str = Field(description="Machine-readable error code.")
    message: str = Field(description="Human-readable error message.")
    detail: str | None = Field(
        default=None,
        description="Optional diagnostic detail (omitted in production).",
    )


class HealthResponse(BaseModel):
    """Response for the ``GET /health`` probe."""

    status: str = Field(description="'ok' when the service is healthy.")
    version: str = Field(description="Application version string.")
    models: ModelsStatus = Field(description="ML model readiness.")


class ModelsStatus(BaseModel):
    """Sub-schema showing which heavy models are loaded."""

    ecapa_tdnn: bool = Field(description="True if ECAPA-TDNN is loaded.")
    whisper: bool = Field(description="True if Whisper is loaded.")


# Re-declare HealthResponse after ModelsStatus is defined (forward-ref fix).
HealthResponse.model_rebuild()


# ---------------------------------------------------------------------------
# Anti-spoofing response models
# ---------------------------------------------------------------------------


class AntiSpoofCheckResponse(BaseModel):
    """Single anti-spoofing check result."""

    check_name: str
    verdict: str
    confidence: float
    latency_ms: float


class AntiSpoofTierResponse(BaseModel):
    """Tier-level anti-spoofing result."""

    tier: str
    verdict: str
    checks: list[AntiSpoofCheckResponse]
    latency_ms: float
    gated: bool


class AntiSpoofResultResponse(BaseModel):
    """Complete anti-spoofing pipeline result."""

    verdict: str
    tiers: list[AntiSpoofTierResponse]
    total_latency_ms: float


# ---------------------------------------------------------------------------
# Template protection response models
# ---------------------------------------------------------------------------


class ProtectedTemplateResponse(BaseModel):
    """Protected biometric template (returned by /enroll when enabled)."""

    template_hash: str
    binary_template: str = Field(description="Base64-encoded binary template.")
    projection_dim: int
    salt: str = Field(description="Base64-encoded salt.")
    version: str
    audio_sha256: str
    model_source: str
    created_at: str


# ---------------------------------------------------------------------------
# Capture security response models
# ---------------------------------------------------------------------------


class CaptureSecurityResponse(BaseModel):
    """Capture security assessment result."""

    verdict: str
    confidence: float
    has_attestation: bool = False
    anomaly_flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# /enroll
# ---------------------------------------------------------------------------


class EnrollResponse(BaseModel):
    """Response for ``POST /enroll``."""

    model_config = {"from_attributes": True}

    audio_sha256: str = Field(description="SHA-256 hex digest of the raw upload.")
    embedding: list[float] | None = Field(
        default=None,
        description="L2-normalised x-vector (192-d). Null when template protection is on.",
    )
    embedding_dim: int = Field(description="Embedding dimensionality.")
    model_source: str = Field(description="ID of the model that produced the embedding.")
    duration_sec: float = Field(description="Effective speech duration after VAD.")
    speech_ratio: float = Field(description="Fraction of audio classified as speech.")
    receipt: AuditReceiptResponse | None = Field(
        default=None,
        description="Signed audit receipt (if signing key is configured).",
    )
    protected_template: ProtectedTemplateResponse | None = Field(
        default=None,
        description="Protected template (when template protection is enabled).",
    )


# ---------------------------------------------------------------------------
# /verify
# ---------------------------------------------------------------------------


class VerifyRequest(BaseModel):
    """Form-companion JSON body for ``POST /verify``.

    The audio file is sent as ``multipart/form-data``; this schema
    describes the **non-file fields** that must be submitted alongside it.
    Because ``multipart/form-data`` transmits everything as strings,
    ``enrollment_embedding`` is sent as a JSON-encoded string that the
    endpoint parses back into ``list[float]``.
    """

    enrollment_embedding: str = Field(
        description=(
            "JSON-encoded list of floats — the enrollment x-vector to compare "
            "against. Example: '[0.012, -0.034, ...]'"
        ),
    )
    liveness_token: str | None = Field(
        default=None,
        description=(
            "Opaque liveness challenge token. If present, a liveness check "
            "is performed alongside biometric verification."
        ),
    )


class VerifyResponse(BaseModel):
    """Response for ``POST /verify``."""

    audio_sha256: str = Field(description="SHA-256 of the probe audio upload.")
    score: float = Field(description="Normalised similarity score [0, 1].")
    raw_score: float = Field(description="Raw cosine similarity [-1, 1].")
    decision: str = Field(description="'ACCEPT' or 'REJECT'.")
    threshold: float = Field(description="Decision threshold applied.")
    liveness: LivenessResultResponse | None = Field(
        default=None,
        description="Liveness check details (if a token was supplied).",
    )
    receipt: AuditReceiptResponse | None = Field(
        default=None,
        description="Signed audit receipt.",
    )
    antispoof: AntiSpoofResultResponse | None = Field(
        default=None,
        description="Anti-spoofing pipeline result (when enabled).",
    )
    capture_security: CaptureSecurityResponse | None = Field(
        default=None,
        description="Capture security assessment (when enabled).",
    )
    profile: str | None = Field(
        default=None,
        description="Active profile name (if any).",
    )


class LivenessResultResponse(BaseModel):
    """Nested liveness details inside a verification response."""

    outcome: str = Field(description="'PASS', 'FAIL', or 'EXPIRED'.")
    match_ratio: float = Field(description="Text similarity ratio [0, 1].")
    threshold: float = Field(description="Minimum ratio required for PASS.")
    transcription: str = Field(description="Normalised Whisper transcription.")
    expected_text: str = Field(description="Challenge text the user was asked to speak.")


# ---------------------------------------------------------------------------
# /liveness/challenge
# ---------------------------------------------------------------------------


class ChallengeResponse(BaseModel):
    """Response for ``POST /liveness/challenge``."""

    display_text: str = Field(
        description="Human-readable text the user must speak aloud.",
    )
    token: str = Field(
        description="Opaque HMAC-signed token to return with the verification request.",
    )
    challenge_type: str = Field(description="'DIGIT_SEQUENCE' or 'WORD_SEQUENCE'.")
    expires_at: float = Field(description="Unix timestamp when the token expires.")


# ---------------------------------------------------------------------------
# /audit
# ---------------------------------------------------------------------------


class AuditRequest(BaseModel):
    """Request body for ``POST /audit``."""

    audio_sha256: str = Field(description="SHA-256 hex digest of the audio to audit.")
    event: str = Field(description="Event label (e.g. 'ENROLL', 'VERIFY').")
    evidence: dict[str, object] = Field(
        default_factory=dict,
        description="Arbitrary key-value evidence to seal into the receipt.",
    )


class AuditReceiptResponse(BaseModel):
    """Serialised audit receipt."""

    receipt_id: str
    version: str
    issuer: str
    issued_at: str
    event: str
    audio_sha256: str
    evidence: dict[str, object]
    payload_hash: str
    signature_b64: str | None = None
    algorithm: str | None = None


# ---------------------------------------------------------------------------
# Forward-reference rebuilds
# ---------------------------------------------------------------------------

EnrollResponse.model_rebuild()
VerifyResponse.model_rebuild()
