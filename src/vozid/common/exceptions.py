"""VozID domain exceptions.

All custom exceptions inherit from a base ``VozIDError`` so callers can
catch broad or narrow depending on context. Each exception carries a
machine-readable ``code`` for structured logging and API error responses.
"""

from __future__ import annotations


class VozIDError(Exception):
    """Root exception for the entire VozID domain."""

    code: str = "VOZID_ERROR"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        self.detail = detail
        super().__init__(message)


# ---------------------------------------------------------------------------
# DSP / Audio pipeline errors
# ---------------------------------------------------------------------------

class AudioLoadError(VozIDError):
    """Raised when raw bytes cannot be decoded into a valid audio signal."""

    code = "AUDIO_LOAD_ERROR"


class AudioTooShortError(VozIDError):
    """Raised when the effective speech duration is below the minimum threshold."""

    code = "AUDIO_TOO_SHORT"


class AudioFormatError(VozIDError):
    """Raised for unsupported container formats or codec issues."""

    code = "AUDIO_FORMAT_ERROR"


class VADError(VozIDError):
    """Raised when Voice Activity Detection fails or finds no speech."""

    code = "VAD_ERROR"


# ---------------------------------------------------------------------------
# Biometrics errors
# ---------------------------------------------------------------------------

class EmbeddingExtractionError(VozIDError):
    """Raised when the ML model fails to produce an embedding vector."""

    code = "EMBEDDING_EXTRACTION_ERROR"


class ScoringError(VozIDError):
    """Raised when similarity scoring encounters invalid inputs."""

    code = "SCORING_ERROR"


# ---------------------------------------------------------------------------
# Liveness / Anti-spoofing errors
# ---------------------------------------------------------------------------

class LivenessCheckError(VozIDError):
    """Raised when the liveness challenge-response validation fails."""

    code = "LIVENESS_CHECK_ERROR"


class TranscriptionError(VozIDError):
    """Raised when Whisper transcription fails or times out."""

    code = "TRANSCRIPTION_ERROR"


# ---------------------------------------------------------------------------
# Security / Chain-of-custody errors
# ---------------------------------------------------------------------------

class IntegrityError(VozIDError):
    """Raised when a hash or signature verification fails."""

    code = "INTEGRITY_ERROR"


class SigningError(VozIDError):
    """Raised when digital signature generation fails."""

    code = "SIGNING_ERROR"


# ---------------------------------------------------------------------------
# Anti-spoofing errors
# ---------------------------------------------------------------------------


class AntiSpoofError(VozIDError):
    """Base exception for anti-spoofing pipeline failures."""

    code = "ANTISPOOF_ERROR"


class SpoofDetectedError(VozIDError):
    """Raised when audio is classified as a spoof / replay attack."""

    code = "SPOOF_DETECTED"


# ---------------------------------------------------------------------------
# Template protection errors
# ---------------------------------------------------------------------------


class TemplateProtectionError(VozIDError):
    """Raised for errors during template protection operations."""

    code = "TEMPLATE_PROTECTION_ERROR"


class TemplateVerificationError(VozIDError):
    """Raised when protected template verification fails."""

    code = "TEMPLATE_VERIFICATION_ERROR"


# ---------------------------------------------------------------------------
# Capture security errors
# ---------------------------------------------------------------------------


class CaptureAttestationError(VozIDError):
    """Raised when device attestation validation fails or is rejected."""

    code = "CAPTURE_ATTESTATION_ERROR"


class CaptureIntegrityError(VozIDError):
    """Raised for capture environment integrity issues."""

    code = "CAPTURE_INTEGRITY_ERROR"


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------


class ProfileError(VozIDError):
    """Raised for invalid or misconfigured profile selections."""

    code = "PROFILE_ERROR"
