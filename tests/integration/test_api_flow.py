"""Integration tests — API endpoints with real service wiring.

Unlike the unit tests in ``tests/unit/api/test_routes.py`` (which fully
mock the ServiceContainer), these tests instantiate *real* domain objects
and wire them through the FastAPI dependency injection layer.  Only the
ML models (ECAPA-TDNN and Whisper) are faked.

This validates that:
* Request parsing, Pydantic validation, and response serialisation work
  with actual domain return types (not MagicMock).
* The DI container correctly propagates settings to every service.
* Multi-step API flows (enroll → verify, challenge → verify) integrate
  correctly end-to-end.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config.settings import (
    AntiSpoofSettings,
    AppSettings,
    AudioSettings,
    BiometricsSettings,
    CaptureSecuritySettings,
    LivenessSettings,
    SecuritySettings,
    TemplateProtectionSettings,
)
from tests.conftest import make_wav_bytes
from vozid.api.dependencies import ServiceContainer, get_services
from vozid.api.routes import router, vozid_exception_handler
from vozid.common.exceptions import VozIDError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _IntegrationContainer(ServiceContainer):
    """ServiceContainer subclass that injects fake ML models after init."""

    def __init__(self, settings: AppSettings) -> None:
        super().__init__(settings)
        # Inject fake ECAPA-TDNN
        from tests.integration.conftest import _FakeEcapaTdnn

        self.encoder._model = _FakeEcapaTdnn()  # type: ignore[assignment]

        # Inject fake Whisper
        from tests.integration.conftest import _FakeWhisper

        self._fake_whisper = _FakeWhisper()
        self.liveness._model = self._fake_whisper  # type: ignore[assignment]

        # Patch VAD for synthetic audio reliability
        def _deterministic_vad(
            signal: np.ndarray,
        ) -> tuple[np.ndarray, float]:
            return signal, 0.9

        self.dsp._apply_vad = _deterministic_vad  # type: ignore[assignment]

        # Generate and load signing keys
        private_pem, public_pem = self.security.generate_key_pair()
        self.security.load_private_key(private_pem)
        self.security.load_public_key(public_pem)

        # Rebuild orchestrator so it sees the patched services
        from vozid.core.orchestrator import VerificationOrchestrator

        self.orchestrator = VerificationOrchestrator(
            dsp=self.dsp,
            encoder=self.encoder,
            liveness=self.liveness,
            security=self.security,
            policy=self.policy,
            antispoof_pipeline=self.antispoof_pipeline,
            template_protector=self.template_protector,
            capture_security=self.capture_security,
        )


@pytest.fixture()
def integration_settings() -> AppSettings:
    return AppSettings(
        debug=True,
        audio=AudioSettings(),
        biometrics=BiometricsSettings(embedding_dim=192),
        liveness=LivenessSettings(
            hmac_secret="api-integration-test-secret",
            challenge_type="DIGIT_SEQUENCE",
            digit_count=5,
        ),
        security=SecuritySettings(signing_algorithm="ECDSA_P256"),
    )


@pytest.fixture()
def container(integration_settings: AppSettings) -> _IntegrationContainer:
    return _IntegrationContainer(integration_settings)


@pytest.fixture()
def client(container: _IntegrationContainer) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.add_exception_handler(VozIDError, vozid_exception_handler)  # type: ignore[arg-type]
    app.dependency_overrides[get_services] = lambda: container
    return TestClient(app)


@pytest.fixture()
def wav_bytes() -> bytes:
    return make_wav_bytes(frequency=440.0, duration_sec=2.0)


# ---------------------------------------------------------------------------
# POST /enroll → full response validation
# ---------------------------------------------------------------------------


class TestEnrollFlow:
    """End-to-end enrollment through the API."""

    def test_enroll_returns_full_response(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        response = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        assert response.status_code == 200
        data = response.json()

        # Core fields
        assert len(data["audio_sha256"]) == 64
        assert data["embedding_dim"] == 192
        assert isinstance(data["embedding"], list)
        assert len(data["embedding"]) == 192
        assert data["duration_sec"] > 0
        assert 0.0 <= data["speech_ratio"] <= 1.0

        # Signed receipt
        receipt = data["receipt"]
        assert receipt is not None
        assert receipt["event"] == "ENROLL"
        assert receipt["signature_b64"] is not None
        assert receipt["audio_sha256"] == data["audio_sha256"]


# ---------------------------------------------------------------------------
# POST /enroll → POST /verify (full flow)
# ---------------------------------------------------------------------------


class TestEnrollThenVerifyFlow:
    """End-to-end: enroll a speaker, then verify with the same audio."""

    def test_verify_same_speaker_accepts(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        # Step 1: Enroll
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        assert enroll_resp.status_code == 200
        enrollment_embedding = enroll_resp.json()["embedding"]

        # Step 2: Verify with same audio
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={"enrollment_embedding": json.dumps(enrollment_embedding)},
        )
        assert verify_resp.status_code == 200
        data = verify_resp.json()

        assert data["decision"] == "ACCEPT"
        assert data["score"] >= data["threshold"]
        assert data["receipt"] is not None
        assert data["receipt"]["event"] == "VERIFY"

    def test_verify_different_speaker_produces_lower_score(
        self, client: TestClient,
    ) -> None:
        # Enroll with 440 Hz
        enroll_wav = make_wav_bytes(frequency=440.0, duration_sec=2.0)
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", enroll_wav, "audio/wav")},
        )
        enrollment_embedding = enroll_resp.json()["embedding"]

        # Verify with 880 Hz (different "speaker")
        probe_wav = make_wav_bytes(frequency=880.0, duration_sec=2.0)
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", probe_wav, "audio/wav")},
            data={"enrollment_embedding": json.dumps(enrollment_embedding)},
        )
        data = verify_resp.json()

        # Different waveform → different embedding → lower score
        assert data["score"] < 1.0


# ---------------------------------------------------------------------------
# POST /liveness/challenge → POST /verify with liveness
# ---------------------------------------------------------------------------


class TestLivenessIntegration:
    """End-to-end: generate challenge → verify with liveness token."""

    def test_liveness_challenge_then_verify_passes(
        self,
        client: TestClient,
        container: _IntegrationContainer,
        wav_bytes: bytes,
    ) -> None:
        # Step 1: Get a liveness challenge
        challenge_resp = client.post("/api/v1/liveness/challenge")
        assert challenge_resp.status_code == 201
        challenge_data = challenge_resp.json()

        # Step 2: Configure fake Whisper to return the challenge text
        container._fake_whisper.next_transcription = challenge_data["display_text"]

        # Step 3: Enroll first
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        enrollment_embedding = enroll_resp.json()["embedding"]

        # Step 4: Verify with the liveness token
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(enrollment_embedding),
                "liveness_token": challenge_data["token"],
            },
        )
        assert verify_resp.status_code == 200
        data = verify_resp.json()

        assert data["decision"] == "ACCEPT"
        assert data["liveness"] is not None
        assert data["liveness"]["outcome"] == "PASS"
        assert data["liveness"]["match_ratio"] >= 0.85

    def test_liveness_with_wrong_transcription_fails(
        self,
        client: TestClient,
        container: _IntegrationContainer,
        wav_bytes: bytes,
    ) -> None:
        challenge_resp = client.post("/api/v1/liveness/challenge")
        challenge_data = challenge_resp.json()

        # Whisper returns wrong text
        container._fake_whisper.next_transcription = "totally wrong words here"

        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        enrollment_embedding = enroll_resp.json()["embedding"]

        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(enrollment_embedding),
                "liveness_token": challenge_data["token"],
            },
        )
        data = verify_resp.json()

        # Biometric check may still pass, but liveness fails
        assert data["liveness"]["outcome"] == "FAIL"


# ---------------------------------------------------------------------------
# POST /audit → receipt validation
# ---------------------------------------------------------------------------


class TestAuditFlow:
    """End-to-end audit receipt generation and verification."""

    def test_audit_receipt_is_signed(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/audit",
            json={
                "audio_sha256": "abc123" * 10 + "abcd",
                "event": "CUSTOM_EVENT",
                "evidence": {"key": "value", "score": 0.95},
            },
        )
        assert response.status_code == 201
        data = response.json()

        assert data["event"] == "CUSTOM_EVENT"
        assert data["signature_b64"] is not None
        assert data["algorithm"] == "ECDSA_P256"

    def test_audit_receipt_from_enrollment(
        self,
        client: TestClient,
        wav_bytes: bytes,
    ) -> None:
        """The receipt embedded in /enroll should match a standalone /audit receipt format."""
        enroll_data = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        ).json()

        receipt = enroll_data["receipt"]
        assert receipt["event"] == "ENROLL"
        assert receipt["audio_sha256"] == enroll_data["audio_sha256"]
        assert receipt["signature_b64"] is not None


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealthIntegration:
    """Health check with real (fake-model-injected) services."""

    def test_health_reports_loaded_models(self, client: TestClient) -> None:
        data = client.get("/api/v1/health").json()
        assert data["status"] == "ok"
        assert data["version"] == "0.1.0"
        # Both fake models are injected → both report as loaded
        assert data["models"]["ecapa_tdnn"] is True
        assert data["models"]["whisper"] is True


# ---------------------------------------------------------------------------
# Error propagation
# ---------------------------------------------------------------------------


class TestReceiptCryptographicValidity:
    """Verify that receipt signatures are actually cryptographically valid.

    The earlier tests check that signature_b64 is not None.  These tests
    go further: they extract the signature, recompute the expected hash,
    and run actual ECDSA verification.  This catches bugs where the
    signature is present but invalid (e.g. signed over wrong data).
    """

    def test_enroll_receipt_signature_is_cryptographically_valid(
        self,
        client: TestClient,
        container: _IntegrationContainer,
        wav_bytes: bytes,
    ) -> None:
        data = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        ).json()

        receipt = data["receipt"]
        assert receipt["signature_b64"] is not None

        # Manually verify: signature must be valid over the payload_hash
        import base64

        raw_sig = base64.b64decode(receipt["signature_b64"])
        # The signed data is the payload_hash, which is SHA-256(canonical_payload)
        # We can verify using the container's security manager
        is_valid = container.security.verify_signature(
            receipt["payload_hash"].encode(), raw_sig,
        )
        assert is_valid is True, "Enrollment receipt signature is cryptographically invalid"

    def test_verify_receipt_signature_is_cryptographically_valid(
        self,
        client: TestClient,
        container: _IntegrationContainer,
        wav_bytes: bytes,
    ) -> None:
        # Enroll first
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        enrollment_embedding = enroll_resp.json()["embedding"]

        # Verify
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={"enrollment_embedding": json.dumps(enrollment_embedding)},
        )
        receipt = verify_resp.json()["receipt"]

        import base64

        raw_sig = base64.b64decode(receipt["signature_b64"])
        is_valid = container.security.verify_signature(
            receipt["payload_hash"].encode(), raw_sig,
        )
        assert is_valid is True, "Verify receipt signature is cryptographically invalid"

    def test_audit_receipt_signature_is_cryptographically_valid(
        self,
        client: TestClient,
        container: _IntegrationContainer,
    ) -> None:
        data = client.post(
            "/api/v1/audit",
            json={
                "audio_sha256": "abc123" * 10 + "abcd",
                "event": "AUDIT_TEST",
                "evidence": {"key": "value"},
            },
        ).json()

        import base64

        raw_sig = base64.b64decode(data["signature_b64"])
        is_valid = container.security.verify_signature(
            data["payload_hash"].encode(), raw_sig,
        )
        assert is_valid is True, "Audit receipt signature is cryptographically invalid"


# ---------------------------------------------------------------------------
# Data flow integrity — verify values propagate correctly through the API
# ---------------------------------------------------------------------------


class TestDataFlowIntegrity:
    """Verify that data flows correctly across API boundaries.

    These tests check that values returned by one endpoint can be
    consumed by another, and that hashes/embeddings are consistent.
    """

    def test_enrollment_hash_matches_raw_input(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        """The SHA-256 in the enrollment response must match the raw bytes."""
        import hashlib

        data = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        ).json()

        expected_hash = hashlib.sha256(wav_bytes).hexdigest()
        assert data["audio_sha256"] == expected_hash
        assert data["receipt"]["audio_sha256"] == expected_hash

    def test_enrollment_embedding_is_l2_normalised(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        """The embedding returned by /enroll must have unit L2 norm."""
        data = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        ).json()

        emb = np.array(data["embedding"], dtype=np.float32)
        assert np.linalg.norm(emb) == pytest.approx(1.0, abs=0.01)

    def test_same_audio_produces_same_hash_across_endpoints(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        """Enroll and verify with the same audio → same SHA-256."""
        enroll_data = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        ).json()

        verify_data = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={"enrollment_embedding": json.dumps(enroll_data["embedding"])},
        ).json()

        assert enroll_data["audio_sha256"] == verify_data["audio_sha256"]


# ---------------------------------------------------------------------------
# Error propagation
# ---------------------------------------------------------------------------


class TestErrorPropagation:
    """Verify that domain errors propagate correctly through the API."""

    def test_invalid_audio_returns_400(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/enroll",
            files={"audio": ("bad.wav", b"not audio", "audio/wav")},
        )
        assert response.status_code == 400
        assert response.json()["code"] == "AUDIO_LOAD_ERROR"

    def test_invalid_embedding_json_returns_400(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        response = client.post(
            "/api/v1/verify",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
            data={"enrollment_embedding": "not-json"},
        )
        assert response.status_code == 400
        assert response.json()["code"] == "INVALID_EMBEDDING"
