"""Verification orchestrator — sequences all subsystems.

The ``VerificationOrchestrator`` is the single entry point for the
``/verify`` endpoint.  It sequences DSP, capture security, anti-spoofing,
biometrics (raw or protected), liveness, and audit receipt generation
into a single coherent verification flow.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vozid.common.exceptions import CaptureAttestationError, SpoofDetectedError
from vozid.common.logging import get_logger

if TYPE_CHECKING:
    from vozid.core.antispoof.pipeline import AntiSpoofPipeline
    from vozid.core.biometrics import SpeakerEncoder
    from vozid.core.capture_security import CaptureSecurityManager
    from vozid.core.dsp import AudioProcessor
    from vozid.core.liveness import LivenessVerifier
    from vozid.core.policy import ProfilePolicy
    from vozid.core.security import IntegrityManager
    from vozid.core.template_protection import TemplateProtector

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SubsystemResult:
    """Outcome of a single subsystem check."""

    subsystem: str
    passed: bool
    confidence: float
    detail: dict[str, Any] = field(default_factory=dict)
    skipped: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    """Complete verification outcome from all subsystems."""

    overall_decision: str
    overall_passed: bool
    audio_sha256: str
    profile_name: str | None
    subsystem_results: tuple[SubsystemResult, ...]
    biometric_score: float
    biometric_raw_score: float
    biometric_threshold: float
    liveness_outcome: str | None
    timestamp: str
    receipt: Any = None

    def to_evidence_dict(self) -> dict[str, Any]:
        """Serialise for audit receipt evidence."""
        return {
            "overall_decision": self.overall_decision,
            "profile": self.profile_name,
            "biometric_score": self.biometric_score,
            "biometric_raw_score": round(self.biometric_raw_score, 6),
            "biometric_threshold": self.biometric_threshold,
            "liveness_outcome": self.liveness_outcome,
            "subsystems": [
                {
                    "name": sr.subsystem,
                    "passed": sr.passed,
                    "skipped": sr.skipped,
                    "confidence": round(sr.confidence, 4),
                }
                for sr in self.subsystem_results
            ],
        }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class VerificationOrchestrator:
    """Sequences all verification subsystems.

    Args:
        dsp: Audio processor.
        encoder: Speaker encoder.
        liveness: Liveness verifier.
        security: Integrity manager.
        policy: Profile policy.
        antispoof_pipeline: Anti-spoofing pipeline (or None if disabled).
        template_protector: Template protector (or None if disabled).
        capture_security: Capture security manager (or None if disabled).
    """

    def __init__(
        self,
        dsp: AudioProcessor,
        encoder: SpeakerEncoder,
        liveness: LivenessVerifier,
        security: IntegrityManager,
        policy: ProfilePolicy,
        antispoof_pipeline: AntiSpoofPipeline | None = None,
        template_protector: TemplateProtector | None = None,
        capture_security: CaptureSecurityManager | None = None,
    ) -> None:
        self._dsp = dsp
        self._encoder = encoder
        self._liveness = liveness
        self._security = security
        self._policy = policy
        self._antispoof = antispoof_pipeline
        self._template_protector = template_protector
        self._capture_security = capture_security

    def run_verification(
        self,
        raw_bytes: bytes,
        enrollment_data: str,
        liveness_token: str | None = None,
        user_secret: bytes | None = None,
        attestation_token: str | None = None,
        attestation_platform: str | None = None,
    ) -> VerificationOutcome:
        """Run the complete verification pipeline.

        Steps:
        1. DSP → ProcessedAudio
        2. Capture security (if enabled)
        3. Anti-spoofing Tier 1 (if enabled)
        4. Extract probe embedding
        5. Biometric comparison (cosine or Hamming)
        6. Anti-spoofing Tier 2 (if enabled)
        7. Liveness check
        8. Aggregate and build receipt
        """
        import datetime

        subsystem_results: list[SubsystemResult] = []

        # 1. DSP
        processed = self._dsp.process(raw_bytes)

        # 2. Capture security
        capture_evidence: dict[str, Any] = {}
        if self._policy.capture_security_enabled and self._capture_security:
            from vozid.core.capture_security import AttestationPlatform, CaptureVerdict

            platform = None
            if attestation_platform:
                try:
                    platform = AttestationPlatform(attestation_platform)
                except ValueError:
                    pass

            capture_result = self._capture_security.assess(
                processed, attestation_token, platform,
            )
            capture_evidence = capture_result.to_evidence_dict()

            if capture_result.verdict is CaptureVerdict.REJECTED and self._policy.require_attestation:
                raise CaptureAttestationError(
                    "Capture security check failed — attestation required.",
                    detail=f"verdict={capture_result.verdict.value}",
                )

            subsystem_results.append(SubsystemResult(
                subsystem="capture_security",
                passed=capture_result.verdict is not CaptureVerdict.REJECTED,
                confidence=capture_result.confidence,
                detail=capture_evidence,
            ))
        else:
            subsystem_results.append(SubsystemResult(
                subsystem="capture_security",
                passed=True,
                confidence=1.0,
                skipped=True,
            ))

        # 3. Anti-spoofing (sync tiers 1 + 2)
        antispoof_evidence: dict[str, Any] = {}
        if self._antispoof and (self._policy.tier1_active or self._policy.tier2_neural_active or self._policy.tier2_challenge_active):
            from vozid.core.antispoof._types import SpoofVerdict

            pipeline_result = self._antispoof.run_sync(
                processed, liveness_token, self._policy.profile_name,
            )
            antispoof_evidence = pipeline_result.to_evidence_dict()

            if pipeline_result.verdict is SpoofVerdict.SPOOF:
                raise SpoofDetectedError(
                    "Audio classified as spoof.",
                    detail=f"verdict={pipeline_result.verdict.value}",
                )

            subsystem_results.append(SubsystemResult(
                subsystem="anti_spoofing",
                passed=pipeline_result.verdict is not SpoofVerdict.SPOOF,
                confidence=1.0 if pipeline_result.verdict is SpoofVerdict.GENUINE else 0.5,
                detail=antispoof_evidence,
            ))
        else:
            subsystem_results.append(SubsystemResult(
                subsystem="anti_spoofing",
                passed=True,
                confidence=1.0,
                skipped=True,
            ))

        # 4. Extract probe embedding
        probe_embedding = self._encoder.extract_embedding(processed)

        # 5. Biometric comparison
        biometric_score = 0.0
        biometric_raw_score = 0.0
        biometric_threshold = 0.0
        biometric_decision = "REJECT"

        if self._policy.template_protection_enabled and self._template_protector and user_secret:
            # Protected domain comparison (Hamming)
            from vozid.core.template_protection import ProtectedTemplate

            enrollment_template = ProtectedTemplate.from_dict(json.loads(enrollment_data))

            probe_template = self._template_protector.protect(
                probe_embedding, user_secret, salt=enrollment_template.salt,
            )
            protected_result = self._template_protector.verify_protected(
                enrollment_template, probe_template,
            )

            biometric_score = protected_result.score
            biometric_raw_score = protected_result.score  # no separate raw in Hamming
            biometric_threshold = protected_result.threshold
            biometric_decision = protected_result.decision.value

            subsystem_results.append(SubsystemResult(
                subsystem="biometrics_protected",
                passed=protected_result.decision.value == "ACCEPT",
                confidence=protected_result.score,
                detail={
                    "hamming_distance": protected_result.hamming_distance,
                    "score": protected_result.score,
                },
            ))
        else:
            # Raw cosine comparison
            from vozid.core.biometrics import VoiceEmbedding

            enrollment_vector = json.loads(enrollment_data)
            enrollment = VoiceEmbedding(
                vector=np.array(enrollment_vector, dtype=np.float32),
                embedding_dim=len(enrollment_vector),
                model_source=probe_embedding.model_source,
                sha256_hex="enrollment",
            )

            result = self._encoder.verify(enrollment, probe_embedding)
            biometric_score = result.score
            biometric_raw_score = result.raw_score
            biometric_threshold = result.threshold
            biometric_decision = result.decision.value

            subsystem_results.append(SubsystemResult(
                subsystem="biometrics",
                passed=result.decision.value == "ACCEPT",
                confidence=result.score,
                detail={"score": result.score, "raw_score": round(result.raw_score, 6)},
            ))

        # 6. Liveness check
        liveness_outcome: str | None = None
        liveness_evidence: dict[str, Any] = {}

        if liveness_token is not None:
            liveness_result = self._liveness.verify_challenge(processed, liveness_token)
            liveness_outcome = liveness_result.outcome.value
            liveness_evidence = {
                "liveness_outcome": liveness_result.outcome.value,
                "liveness_match_ratio": round(liveness_result.match_ratio, 4),
            }
            subsystem_results.append(SubsystemResult(
                subsystem="liveness",
                passed=liveness_result.outcome.value == "PASS",
                confidence=liveness_result.match_ratio,
                detail=liveness_evidence,
            ))
        elif self._policy.liveness_required:
            # Required but no token provided → fail
            liveness_outcome = "MISSING"
            subsystem_results.append(SubsystemResult(
                subsystem="liveness",
                passed=False,
                confidence=0.0,
                detail={"reason": "liveness_required_but_no_token"},
            ))
        else:
            subsystem_results.append(SubsystemResult(
                subsystem="liveness",
                passed=True,
                confidence=1.0,
                skipped=True,
            ))

        # 7. Aggregate overall decision
        overall_passed = all(
            sr.passed for sr in subsystem_results if not sr.skipped
        )
        overall_decision = "ACCEPT" if overall_passed else "REJECT"

        # 8. Build audit receipt
        receipt = self._security.build_audit_receipt(
            audio_sha256=processed.sha256_hex,
            event="VERIFY",
            evidence={
                "score": biometric_score,
                "raw_score": round(biometric_raw_score, 6),
                "decision": overall_decision,
                "threshold": biometric_threshold,
                "profile": self._policy.profile_name,
                **liveness_evidence,
                **antispoof_evidence,
                **capture_evidence,
            },
        )

        return VerificationOutcome(
            overall_decision=overall_decision,
            overall_passed=overall_passed,
            audio_sha256=processed.sha256_hex,
            profile_name=self._policy.profile_name,
            subsystem_results=tuple(subsystem_results),
            biometric_score=biometric_score,
            biometric_raw_score=biometric_raw_score,
            biometric_threshold=biometric_threshold,
            liveness_outcome=liveness_outcome,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            receipt=receipt,
        )
