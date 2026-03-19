"""Integration tests — full pipeline with multiple subsystems.

Validates that the complete verification pipeline (DSP → capture
security → biometrics → liveness → audit receipt) works end-to-end
with real domain objects, and that backward compatibility is preserved
when no profile is set.
"""

from __future__ import annotations

import base64
import hashlib
import json

import numpy as np
import pytest

from config.settings import (
    AppSettings,
    AudioSettings,
    BiometricsSettings,
    CaptureSecuritySettings,
    LivenessSettings,
    SecuritySettings,
    TemplateProtectionSettings,
)
from tests.conftest import make_wav_bytes
from vozid.core.biometrics import Decision, SpeakerEncoder
from vozid.core.capture_security import CaptureSecurityManager, CaptureVerdict
from vozid.core.dsp import AudioProcessor
from vozid.core.liveness import LivenessVerifier
from vozid.core.orchestrator import VerificationOrchestrator
from vozid.core.policy import ProfilePolicy
from vozid.core.security import IntegrityManager
from vozid.core.template_protection import TemplateProtector


# ---------------------------------------------------------------------------
# Fixtures (integration-level: real services, fake ML)
# ---------------------------------------------------------------------------


@pytest.fixture()
def audio_processor() -> AudioProcessor:
    processor = AudioProcessor(AudioSettings())

    def _deterministic_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
        return signal, 0.9

    processor._apply_vad = _deterministic_vad  # type: ignore[assignment]
    return processor


@pytest.fixture()
def speaker_encoder() -> SpeakerEncoder:
    from tests.integration.conftest import _FakeEcapaTdnn

    encoder = SpeakerEncoder(BiometricsSettings(embedding_dim=192))
    encoder._model = _FakeEcapaTdnn()  # type: ignore[assignment]
    return encoder


@pytest.fixture()
def liveness_with_whisper() -> LivenessVerifier:
    from tests.integration.conftest import _FakeWhisper

    verifier = LivenessVerifier(LivenessSettings(
        hmac_secret="pipeline-test-secret",
        challenge_type="DIGIT_SEQUENCE",
    ))
    fake_whisper = _FakeWhisper()
    verifier._model = fake_whisper  # type: ignore[assignment]
    return verifier, fake_whisper  # type: ignore[return-value]


@pytest.fixture()
def integrity_manager() -> IntegrityManager:
    mgr = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
    private_pem, public_pem = mgr.generate_key_pair()
    mgr.load_private_key(private_pem)
    mgr.load_public_key(public_pem)
    return mgr


@pytest.fixture()
def wav_bytes() -> bytes:
    return make_wav_bytes(frequency=440.0, duration_sec=2.0)


@pytest.fixture()
def wav_bytes_different() -> bytes:
    return make_wav_bytes(frequency=880.0, duration_sec=2.0)


# ---------------------------------------------------------------------------
# Full pipeline: DSP → Biometrics → Security (default config)
# ---------------------------------------------------------------------------


class TestDefaultPipelineBackwardCompat:
    """Default config (no profile) → orchestrator produces same results
    as the old direct pipeline.
    """

    def test_same_audio_accepts_with_receipt(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        settings = AppSettings(
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
        )
        policy = ProfilePolicy.from_settings(settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
        )

        # Enroll
        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        enrollment_json = json.dumps(embedding.to_list())

        # Verify
        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
        )

        assert outcome.overall_passed is True
        assert outcome.overall_decision == "ACCEPT"
        assert outcome.biometric_score >= 0.70  # above default threshold
        assert outcome.audio_sha256 == hashlib.sha256(wav_bytes).hexdigest()
        assert outcome.receipt is not None
        assert integrity_manager.verify_audit_receipt(outcome.receipt) is True
        assert outcome.profile_name is None

    def test_different_audio_produces_lower_score(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
        wav_bytes_different: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        settings = AppSettings(
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
        )
        policy = ProfilePolicy.from_settings(settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
        )

        # Enroll with 440Hz
        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        enrollment_json = json.dumps(embedding.to_list())

        # Verify with 880Hz
        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes_different,
            enrollment_data=enrollment_json,
        )

        assert outcome.biometric_score < 1.0


# ---------------------------------------------------------------------------
# Full pipeline with template protection
# ---------------------------------------------------------------------------


class TestTemplateProtectedPipeline:
    """Orchestrator with template protection enabled."""

    def test_protected_verification_same_secret(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        tpl_settings = TemplateProtectionSettings(
            enabled=True, projection_dim=256, similarity_threshold=0.55,
        )
        settings = AppSettings(
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
            template_protection=tpl_settings,
        )
        policy = ProfilePolicy.from_settings(settings)
        protector = TemplateProtector(tpl_settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
            template_protector=protector,
        )

        # Enroll with template protection
        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        user_secret = b"test-user-secret-key-123"
        template = protector.protect(embedding, user_secret)
        enrollment_json = json.dumps(template.to_dict())

        # Verify with same secret
        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
            user_secret=user_secret,
        )

        assert outcome.overall_passed is True
        assert outcome.overall_decision == "ACCEPT"
        assert outcome.biometric_score >= 0.55

    def test_protected_verification_different_secret_rejects(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        tpl_settings = TemplateProtectionSettings(
            enabled=True, projection_dim=256, similarity_threshold=0.55,
        )
        settings = AppSettings(
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
            template_protection=tpl_settings,
        )
        policy = ProfilePolicy.from_settings(settings)
        protector = TemplateProtector(tpl_settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
            template_protector=protector,
        )

        # Enroll with one secret
        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        template = protector.protect(embedding, b"secret-one")
        enrollment_json = json.dumps(template.to_dict())

        # Verify with a different secret
        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
            user_secret=b"secret-two",
        )

        assert outcome.overall_passed is False
        assert outcome.overall_decision == "REJECT"


# ---------------------------------------------------------------------------
# Full pipeline with capture security
# ---------------------------------------------------------------------------


class TestCaptureSecurityPipeline:
    """Orchestrator with capture security enabled."""

    def test_capture_plausible_passes(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        cap_settings = CaptureSecuritySettings(
            enabled=True,
            require_attestation=False,
            environment_analysis_enabled=True,
        )
        settings = AppSettings(
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
            capture_security=cap_settings,
        )
        policy = ProfilePolicy.from_settings(settings)
        capture_mgr = CaptureSecurityManager(cap_settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
            capture_security=capture_mgr,
        )

        # Enroll
        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        enrollment_json = json.dumps(embedding.to_list())

        # Verify
        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
        )

        assert outcome.overall_passed is True
        # Capture security should be a non-skipped subsystem result
        capture_results = [
            sr for sr in outcome.subsystem_results
            if sr.subsystem == "capture_security"
        ]
        assert len(capture_results) == 1
        assert capture_results[0].skipped is False
        assert capture_results[0].passed is True


# ---------------------------------------------------------------------------
# Full pipeline with liveness (required policy)
# ---------------------------------------------------------------------------


class TestLivenessPolicyPipeline:
    """Orchestrator with liveness required by policy."""

    def test_liveness_required_no_token_rejects(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        settings = AppSettings(
            profile="B",
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
        )
        policy = ProfilePolicy.from_settings(settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
        )

        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        enrollment_json = json.dumps(embedding.to_list())

        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
        )

        assert outcome.overall_passed is False
        assert outcome.liveness_outcome == "MISSING"

    def test_liveness_required_with_correct_token_passes(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, fake_whisper = liveness_with_whisper
        settings = AppSettings(
            profile="B",
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
        )
        policy = ProfilePolicy.from_settings(settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
        )

        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        enrollment_json = json.dumps(embedding.to_list())

        # Generate challenge and set fake whisper to return correct text
        challenge = verifier.generate_challenge()
        fake_whisper.next_transcription = challenge.display_text

        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
            liveness_token=challenge.token,
        )

        assert outcome.overall_passed is True
        assert outcome.liveness_outcome == "PASS"


# ---------------------------------------------------------------------------
# Receipt chain of custody through orchestrator
# ---------------------------------------------------------------------------


class TestOrchestratorReceiptIntegrity:
    """Receipt produced by the orchestrator is cryptographically valid."""

    def test_receipt_is_signed_and_valid(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        settings = AppSettings(
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
        )
        policy = ProfilePolicy.from_settings(settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
        )

        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        enrollment_json = json.dumps(embedding.to_list())

        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
        )

        assert outcome.receipt is not None
        assert outcome.receipt.event == "VERIFY"
        assert outcome.receipt.signature_b64 is not None
        assert integrity_manager.verify_audit_receipt(outcome.receipt) is True

    def test_receipt_audio_hash_matches(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        liveness_with_whisper: tuple,
        integrity_manager: IntegrityManager,
        wav_bytes: bytes,
    ) -> None:
        verifier, _ = liveness_with_whisper
        settings = AppSettings(
            liveness=LivenessSettings(hmac_secret="pipeline-test-secret"),
        )
        policy = ProfilePolicy.from_settings(settings)

        orchestrator = VerificationOrchestrator(
            dsp=audio_processor,
            encoder=speaker_encoder,
            liveness=verifier,
            security=integrity_manager,
            policy=policy,
        )

        processed = audio_processor.process(wav_bytes)
        embedding = speaker_encoder.extract_embedding(processed)
        enrollment_json = json.dumps(embedding.to_list())

        outcome = orchestrator.run_verification(
            raw_bytes=wav_bytes,
            enrollment_data=enrollment_json,
        )

        expected_hash = hashlib.sha256(wav_bytes).hexdigest()
        assert outcome.audio_sha256 == expected_hash
        assert outcome.receipt.audio_sha256 == expected_hash
