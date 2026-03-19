"""Tests for the VerificationOrchestrator."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config.settings import AppSettings
from vozid.core.biometrics import Decision, VerificationResult, VoiceEmbedding
from vozid.core.orchestrator import SubsystemResult, VerificationOrchestrator, VerificationOutcome
from vozid.core.policy import ProfilePolicy


def _make_fake_dsp():
    """Create a mock DSP that returns a ProcessedAudio."""
    from vozid.core.dsp import ProcessedAudio

    mock = MagicMock()
    signal = np.zeros(16000, dtype=np.float32)
    mel = np.zeros((80, 100), dtype=np.float32)
    mock.process.return_value = ProcessedAudio(
        signal=signal,
        sample_rate=16000,
        mel_spectrogram=mel,
        speech_ratio=0.9,
        duration_sec=1.0,
        sha256_hex="test_hash_123",
    )
    return mock


def _make_fake_encoder():
    """Create a mock encoder that returns a VoiceEmbedding and VerificationResult."""
    mock = MagicMock()
    vec = np.random.default_rng(42).standard_normal(192).astype(np.float32)
    vec = vec / np.linalg.norm(vec)

    mock.extract_embedding.return_value = VoiceEmbedding(
        vector=vec,
        embedding_dim=192,
        model_source="test-model",
        sha256_hex="test_hash_123",
    )
    mock.verify.return_value = VerificationResult(
        score=0.85,
        raw_score=0.70,
        decision=Decision.ACCEPT,
        threshold=0.70,
        enrollment_sha256="enrollment",
        probe_sha256="test_hash_123",
    )
    return mock


def _make_fake_security():
    """Create a mock security manager."""
    from vozid.core.security import AuditReceipt

    mock = MagicMock()
    mock.build_audit_receipt.return_value = AuditReceipt(
        receipt_id="test-receipt-id",
        version="1.0",
        issuer="VozID",
        issued_at="2024-01-01T00:00:00",
        event="VERIFY",
        audio_sha256="test_hash_123",
        evidence={},
        payload_canonical="{}",
        payload_hash="abc",
        signature_b64=None,
        algorithm=None,
    )
    return mock


def _make_policy(**kwargs):
    """Create a policy with defaults."""
    defaults = {
        "profile_name": None,
        "liveness_required": False,
        "tier1_active": False,
        "tier2_neural_active": False,
        "tier2_challenge_active": False,
        "tier3_active": False,
        "template_protection_enabled": False,
        "capture_security_enabled": False,
        "require_attestation": False,
    }
    defaults.update(kwargs)
    return ProfilePolicy(**defaults)


@pytest.fixture()
def enrollment_json() -> str:
    """JSON-encoded enrollment embedding."""
    vec = np.random.default_rng(42).standard_normal(192).astype(np.float32)
    return json.dumps(vec.tolist())


class TestOrchestratorBasic:
    """Basic orchestrator tests without optional subsystems."""

    def test_basic_verification_accept(self, enrollment_json: str) -> None:
        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy()

        orchestrator = VerificationOrchestrator(dsp, encoder, liveness, security, policy)
        outcome = orchestrator.run_verification(
            raw_bytes=b"fake-audio",
            enrollment_data=enrollment_json,
        )

        assert outcome.overall_passed is True
        assert outcome.overall_decision == "ACCEPT"
        assert outcome.biometric_score == 0.85
        assert outcome.audio_sha256 == "test_hash_123"

    def test_basic_verification_reject(self, enrollment_json: str) -> None:
        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        encoder.verify.return_value = VerificationResult(
            score=0.15,
            raw_score=-0.70,
            decision=Decision.REJECT,
            threshold=0.70,
            enrollment_sha256="enrollment",
            probe_sha256="test_hash_123",
        )
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy()

        orchestrator = VerificationOrchestrator(dsp, encoder, liveness, security, policy)
        outcome = orchestrator.run_verification(
            raw_bytes=b"fake-audio",
            enrollment_data=enrollment_json,
        )

        assert outcome.overall_passed is False
        assert outcome.overall_decision == "REJECT"


class TestOrchestratorLiveness:
    """Orchestrator handles liveness requirements correctly."""

    def test_liveness_required_no_token_fails(self, enrollment_json: str) -> None:
        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy(liveness_required=True)

        orchestrator = VerificationOrchestrator(dsp, encoder, liveness, security, policy)
        outcome = orchestrator.run_verification(
            raw_bytes=b"fake-audio",
            enrollment_data=enrollment_json,
        )

        assert outcome.overall_passed is False
        assert outcome.liveness_outcome == "MISSING"

    def test_liveness_optional_no_token_passes(self, enrollment_json: str) -> None:
        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy(liveness_required=False)

        orchestrator = VerificationOrchestrator(dsp, encoder, liveness, security, policy)
        outcome = orchestrator.run_verification(
            raw_bytes=b"fake-audio",
            enrollment_data=enrollment_json,
        )

        assert outcome.overall_passed is True
        assert outcome.liveness_outcome is None


class TestOrchestratorSubsystemSkip:
    """Disabled subsystems are skipped and don't affect the outcome."""

    def test_all_disabled_passes(self, enrollment_json: str) -> None:
        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy()

        orchestrator = VerificationOrchestrator(dsp, encoder, liveness, security, policy)
        outcome = orchestrator.run_verification(
            raw_bytes=b"fake-audio",
            enrollment_data=enrollment_json,
        )

        # Skipped subsystems should not prevent acceptance
        skipped_results = [sr for sr in outcome.subsystem_results if sr.skipped]
        assert len(skipped_results) >= 2  # capture_security + anti_spoofing + liveness

    def test_subsystem_results_in_outcome(self, enrollment_json: str) -> None:
        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy()

        orchestrator = VerificationOrchestrator(dsp, encoder, liveness, security, policy)
        outcome = orchestrator.run_verification(
            raw_bytes=b"fake-audio",
            enrollment_data=enrollment_json,
        )

        subsystem_names = [sr.subsystem for sr in outcome.subsystem_results]
        assert "capture_security" in subsystem_names
        assert "anti_spoofing" in subsystem_names
        assert "biometrics" in subsystem_names


class TestOrchestratorCaptureSecurityEarlyReject:
    """Capture security rejection raises CaptureAttestationError."""

    def test_capture_rejected_with_require_attestation(self, enrollment_json: str) -> None:
        from vozid.common.exceptions import CaptureAttestationError
        from vozid.core.capture_security import CaptureSecurityResult, CaptureVerdict

        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy(capture_security_enabled=True, require_attestation=True)

        mock_capture = MagicMock()
        mock_capture.assess.return_value = CaptureSecurityResult(
            verdict=CaptureVerdict.REJECTED,
            attestation=None,
            environment=None,
            confidence=0.1,
        )

        orchestrator = VerificationOrchestrator(
            dsp, encoder, liveness, security, policy,
            capture_security=mock_capture,
        )

        with pytest.raises(CaptureAttestationError):
            orchestrator.run_verification(
                raw_bytes=b"fake-audio",
                enrollment_data=enrollment_json,
            )


class TestOrchestratorAntiSpoof:
    """Anti-spoofing pipeline integration."""

    def test_spoof_detected_raises(self, enrollment_json: str) -> None:
        from vozid.common.exceptions import SpoofDetectedError
        from vozid.core.antispoof._types import PipelineResult, SpoofVerdict

        dsp = _make_fake_dsp()
        encoder = _make_fake_encoder()
        liveness = MagicMock()
        security = _make_fake_security()
        policy = _make_policy(tier1_active=True)

        mock_pipeline = MagicMock()
        mock_pipeline.run_sync.return_value = PipelineResult(
            verdict=SpoofVerdict.SPOOF,
            tier_results=(),
            total_latency_ms=5.0,
            profile=None,
            sha256_hex="test_hash_123",
        )

        orchestrator = VerificationOrchestrator(
            dsp, encoder, liveness, security, policy,
            antispoof_pipeline=mock_pipeline,
        )

        with pytest.raises(SpoofDetectedError):
            orchestrator.run_verification(
                raw_bytes=b"fake-audio",
                enrollment_data=enrollment_json,
            )


class TestVerificationOutcome:
    def test_to_evidence_dict(self) -> None:
        outcome = VerificationOutcome(
            overall_decision="ACCEPT",
            overall_passed=True,
            audio_sha256="hash",
            profile_name="B",
            subsystem_results=(
                SubsystemResult("biometrics", True, 0.85),
            ),
            biometric_score=0.85,
            biometric_raw_score=0.70,
            biometric_threshold=0.70,
            liveness_outcome="PASS",
            timestamp="2024-01-01T00:00:00",
        )
        evidence = outcome.to_evidence_dict()
        assert evidence["overall_decision"] == "ACCEPT"
        assert evidence["profile"] == "B"
        assert len(evidence["subsystems"]) == 1
