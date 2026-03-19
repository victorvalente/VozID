"""Core domain logic — DSP, biometrics, liveness, and security."""

from vozid.core.biometrics import (
    Decision,
    SpeakerEncoder,
    VerificationResult,
    VoiceEmbedding,
)
from vozid.core.dsp import AudioProcessor, ProcessedAudio
from vozid.core.liveness import (
    Challenge,
    ChallengeType,
    LivenessOutcome,
    LivenessResult,
    LivenessVerifier,
    Transcription,
)
from vozid.core.security import (
    AuditReceipt,
    IntegrityManager,
    SigningAlgorithm,
)

__all__ = [
    "AudioProcessor",
    "AuditReceipt",
    "Challenge",
    "ChallengeType",
    "Decision",
    "IntegrityManager",
    "LivenessOutcome",
    "LivenessResult",
    "LivenessVerifier",
    "ProcessedAudio",
    "SigningAlgorithm",
    "SpeakerEncoder",
    "Transcription",
    "VerificationResult",
    "VoiceEmbedding",
]
