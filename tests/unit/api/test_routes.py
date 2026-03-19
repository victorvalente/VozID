"""Unit tests for vozid.api.routes — FastAPI endpoints."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vozid.api.dependencies import get_services
from vozid.api.routes import router, vozid_exception_handler
from vozid.common.exceptions import (
    AudioLoadError,
    AudioTooShortError,
    LivenessCheckError,
    SpoofDetectedError,
    VozIDError,
)
from vozid.core.biometrics import Decision, VerificationResult, VoiceEmbedding
from vozid.core.liveness import (
    Challenge,
    ChallengeType,
    LivenessOutcome,
    LivenessResult,
    Transcription,
)
from vozid.core.orchestrator import SubsystemResult, VerificationOutcome
from vozid.core.security import AuditReceipt, SigningAlgorithm


# ---------------------------------------------------------------------------
# Test app factory
# ---------------------------------------------------------------------------


def _build_test_app(mock_services: MagicMock) -> FastAPI:
    """Create a FastAPI test app with mocked services."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.add_exception_handler(VozIDError, vozid_exception_handler)  # type: ignore[arg-type]
    app.dependency_overrides[get_services] = lambda: mock_services
    return app


# ---------------------------------------------------------------------------
# Mock data builders
# ---------------------------------------------------------------------------


def _make_mock_processed_audio() -> MagicMock:
    audio = MagicMock()
    audio.sha256_hex = "abc123def456"
    audio.duration_sec = 2.0
    audio.speech_ratio = 0.85
    return audio


def _make_mock_embedding(dim: int = 192) -> VoiceEmbedding:
    vec = np.random.default_rng(0).standard_normal(dim).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return VoiceEmbedding(
        vector=vec,
        embedding_dim=dim,
        model_source="test-ecapa-tdnn",
        sha256_hex="abc123def456",
    )


def _make_mock_receipt() -> AuditReceipt:
    return AuditReceipt(
        receipt_id="11111111-2222-3333-4444-555555555555",
        version="1.0",
        issuer="VozID",
        issued_at="2025-01-01T00:00:00+00:00",
        event="TEST",
        audio_sha256="abc123def456",
        evidence={"key": "value"},
        payload_canonical='{"test":"data"}',
        payload_hash="a" * 64,
        signature_b64=None,
        algorithm=None,
    )


def _make_mock_challenge() -> Challenge:
    return Challenge(
        display_text="one two three four five",
        expected_normalised="one two three four five",
        token="payload.signature",
        challenge_type=ChallengeType.DIGIT_SEQUENCE,
        created_at=1700000000.0,
        expires_at=1700000060.0,
    )


def _make_mock_verification_result() -> VerificationResult:
    return VerificationResult(
        score=0.87,
        raw_score=0.74,
        decision=Decision.ACCEPT,
        threshold=0.70,
        enrollment_sha256="enrollment",
        probe_sha256="abc123def456",
    )


def _make_mock_liveness_result() -> LivenessResult:
    return LivenessResult(
        outcome=LivenessOutcome.PASS,
        match_ratio=0.95,
        threshold=0.85,
        transcription=Transcription(
            raw_text="one two three four five",
            normalised_text="one two three four five",
            language="en",
            sha256_hex="abc123def456",
        ),
        expected_text="one two three four five",
        sha256_hex="abc123def456",
    )


def _make_verification_outcome(
    *,
    decision: str = "ACCEPT",
    score: float = 0.87,
    raw_score: float = 0.74,
    threshold: float = 0.70,
    liveness_outcome: str | None = None,
) -> VerificationOutcome:
    return VerificationOutcome(
        overall_decision=decision,
        overall_passed=decision == "ACCEPT",
        audio_sha256="abc123def456",
        profile_name=None,
        subsystem_results=(
            SubsystemResult("capture_security", True, 1.0, skipped=True),
            SubsystemResult("anti_spoofing", True, 1.0, skipped=True),
            SubsystemResult("biometrics", decision == "ACCEPT", score, detail={
                "score": score, "raw_score": round(raw_score, 6),
            }),
            SubsystemResult("liveness", True, 1.0, detail={
                "liveness_outcome": liveness_outcome,
                "liveness_match_ratio": 0.95,
                "threshold": 0.85,
                "transcription": "one two three four five",
                "expected_text": "one two three four five",
            } if liveness_outcome else {}, skipped=liveness_outcome is None),
        ),
        biometric_score=score,
        biometric_raw_score=raw_score,
        biometric_threshold=threshold,
        liveness_outcome=liveness_outcome,
        timestamp="2025-01-01T00:00:00",
        receipt=_make_mock_receipt(),
    )


def _dummy_wav_bytes() -> bytes:
    """Minimal valid file bytes (the actual decoding is mocked)."""
    return b"RIFF" + b"\x00" * 100


def _build_services() -> MagicMock:
    """Create a fully-wired mock ServiceContainer."""
    services = MagicMock()

    # DSP
    services.dsp.process.return_value = _make_mock_processed_audio()

    # Biometrics
    services.encoder.extract_embedding.return_value = _make_mock_embedding()
    services.encoder.verify.return_value = _make_mock_verification_result()
    services.encoder.is_loaded = True

    # Liveness
    services.liveness.generate_challenge.return_value = _make_mock_challenge()
    services.liveness.verify_challenge.return_value = _make_mock_liveness_result()
    services.liveness.is_loaded = False

    # Security
    services.security.build_audit_receipt.return_value = _make_mock_receipt()

    # Template protection (disabled by default)
    services.template_protector = None

    # Orchestrator — mock that returns a VerificationOutcome
    services.orchestrator = MagicMock()
    services.orchestrator.run_verification.return_value = _make_verification_outcome()

    return services


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_services() -> MagicMock:
    return _build_services()


@pytest.fixture()
def client(mock_services: MagicMock) -> TestClient:
    app = _build_test_app(mock_services)
    return TestClient(app)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Tests for the health probe."""

    def test_returns_200(self, client: TestClient) -> None:
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_response_body(self, client: TestClient) -> None:
        data = client.get("/api/v1/health").json()
        assert data["status"] == "ok"
        assert data["version"] == "0.1.0"
        assert data["models"]["ecapa_tdnn"] is True
        assert data["models"]["whisper"] is False


# ---------------------------------------------------------------------------
# POST /enroll
# ---------------------------------------------------------------------------


class TestEnrollEndpoint:
    """Tests for the enroll endpoint."""

    def test_returns_200_with_embedding(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["audio_sha256"] == "abc123def456"
        assert data["embedding_dim"] == 192
        assert data["model_source"] == "test-ecapa-tdnn"
        assert isinstance(data["embedding"], list)

    def test_receipt_is_included(self, client: TestClient) -> None:
        data = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        ).json()
        assert data["receipt"] is not None
        assert data["receipt"]["receipt_id"] is not None

    def test_dsp_is_called_with_raw_bytes(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        )
        mock_services.dsp.process.assert_called_once()


# ---------------------------------------------------------------------------
# POST /verify
# ---------------------------------------------------------------------------


class TestVerifyEndpoint:
    """Tests for the verify endpoint (via orchestrator)."""

    def _post_verify(
        self,
        client: TestClient,
        *,
        liveness_token: str | None = None,
    ) -> dict:
        form_data = {
            "enrollment_embedding": json.dumps([0.1] * 192),
        }
        if liveness_token is not None:
            form_data["liveness_token"] = liveness_token

        response = client.post(
            "/api/v1/verify",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
            data=form_data,
        )
        return {"response": response, "data": response.json()}

    def test_returns_200_with_decision(self, client: TestClient) -> None:
        result = self._post_verify(client)
        assert result["response"].status_code == 200
        data = result["data"]
        assert data["decision"] == "ACCEPT"
        assert data["score"] == 0.87
        assert data["threshold"] == 0.70

    def test_without_liveness_token(self, client: TestClient) -> None:
        data = self._post_verify(client)["data"]
        assert data["liveness"] is None

    def test_with_liveness_token(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        # Configure orchestrator to return outcome with liveness
        mock_services.orchestrator.run_verification.return_value = (
            _make_verification_outcome(liveness_outcome="PASS")
        )
        data = self._post_verify(client, liveness_token="tok.sig")["data"]
        assert data["liveness"] is not None
        assert data["liveness"]["outcome"] == "PASS"

    def test_invalid_embedding_returns_400(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/verify",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
            data={"enrollment_embedding": "not json"},
        )
        assert response.status_code == 400
        assert response.json()["code"] == "INVALID_EMBEDDING"

    def test_receipt_included(self, client: TestClient) -> None:
        data = self._post_verify(client)["data"]
        assert data["receipt"] is not None

    def test_orchestrator_called(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        self._post_verify(client)
        mock_services.orchestrator.run_verification.assert_called_once()


# ---------------------------------------------------------------------------
# POST /liveness/challenge
# ---------------------------------------------------------------------------


class TestLivenessChallengeEndpoint:
    """Tests for the liveness challenge endpoint."""

    def test_returns_201(self, client: TestClient) -> None:
        response = client.post("/api/v1/liveness/challenge")
        assert response.status_code == 201

    def test_response_body(self, client: TestClient) -> None:
        data = client.post("/api/v1/liveness/challenge").json()
        assert data["display_text"] == "one two three four five"
        assert data["token"] == "payload.signature"
        assert data["challenge_type"] == "DIGIT_SEQUENCE"
        assert isinstance(data["expires_at"], float)


# ---------------------------------------------------------------------------
# POST /audit
# ---------------------------------------------------------------------------


class TestAuditEndpoint:
    """Tests for the audit receipt endpoint."""

    def test_returns_201(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/audit",
            json={
                "audio_sha256": "abc123",
                "event": "ENROLL",
                "evidence": {"key": "value"},
            },
        )
        assert response.status_code == 201

    def test_response_body(self, client: TestClient) -> None:
        data = client.post(
            "/api/v1/audit",
            json={
                "audio_sha256": "abc123",
                "event": "ENROLL",
                "evidence": {},
            },
        ).json()
        assert data["receipt_id"] is not None
        assert data["event"] == "TEST"  # From the mock receipt

    def test_security_service_called(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        client.post(
            "/api/v1/audit",
            json={
                "audio_sha256": "abc",
                "event": "VERIFY",
                "evidence": {"score": 0.9},
            },
        )
        mock_services.security.build_audit_receipt.assert_called_once()


# ---------------------------------------------------------------------------
# Argument flow verification
# ---------------------------------------------------------------------------


class TestArgumentFlow:
    """Verify that route handlers pass correct data to services."""

    def test_enroll_passes_exact_uploaded_bytes_to_dsp(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        raw = _dummy_wav_bytes()
        client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", raw, "audio/wav")},
        )
        call_args = mock_services.dsp.process.call_args
        assert call_args.args[0] == raw

    def test_enroll_calls_extract_embedding_with_processed_audio(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        )
        call_args = mock_services.encoder.extract_embedding.call_args
        # Must receive the ProcessedAudio returned by dsp.process
        assert call_args.args[0] is mock_services.dsp.process.return_value

    def test_verify_passes_enrollment_to_orchestrator(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        """The JSON-encoded enrollment embedding must be passed to the orchestrator."""
        enrollment_vector = [0.1, 0.2, 0.3] + [0.0] * 189
        client.post(
            "/api/v1/verify",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
            data={"enrollment_embedding": json.dumps(enrollment_vector)},
        )
        call_kwargs = mock_services.orchestrator.run_verification.call_args.kwargs
        assert call_kwargs["enrollment_data"] == json.dumps(enrollment_vector)

    def test_verify_passes_liveness_token_to_orchestrator(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        client.post(
            "/api/v1/verify",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
            data={
                "enrollment_embedding": json.dumps([0.1] * 192),
                "liveness_token": "my-opaque-token.signature",
            },
        )
        call_kwargs = mock_services.orchestrator.run_verification.call_args.kwargs
        assert call_kwargs["liveness_token"] == "my-opaque-token.signature"

    def test_audit_passes_request_body_to_security(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        client.post(
            "/api/v1/audit",
            json={
                "audio_sha256": "hash_xyz",
                "event": "CUSTOM_EVENT",
                "evidence": {"key": "val", "score": 0.9},
            },
        )
        call_args = mock_services.security.build_audit_receipt.call_args
        assert call_args.kwargs["audio_sha256"] == "hash_xyz"
        assert call_args.kwargs["event"] == "CUSTOM_EVENT"
        assert call_args.kwargs["evidence"] == {"key": "val", "score": 0.9}

    def test_enroll_receipt_uses_correct_event_and_hash(
        self, client: TestClient, mock_services: MagicMock,
    ) -> None:
        """The /enroll route must pass event='ENROLL' and the correct SHA-256."""
        client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        )
        call_args = mock_services.security.build_audit_receipt.call_args
        assert call_args.kwargs["event"] == "ENROLL"
        assert call_args.kwargs["audio_sha256"] == "abc123def456"


class TestExceptionHandler:
    """Tests for the global VozIDError → HTTP status mapping."""

    def test_audio_load_error_returns_400(
        self, mock_services: MagicMock,
    ) -> None:
        mock_services.dsp.process.side_effect = AudioLoadError("bad audio")
        client = TestClient(_build_test_app(mock_services))

        response = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        )
        assert response.status_code == 400
        data = response.json()
        assert data["code"] == "AUDIO_LOAD_ERROR"

    def test_audio_too_short_returns_422(
        self, mock_services: MagicMock,
    ) -> None:
        mock_services.dsp.process.side_effect = AudioTooShortError("too short")
        client = TestClient(_build_test_app(mock_services))

        response = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        )
        assert response.status_code == 422

    def test_spoof_detected_returns_403(
        self, mock_services: MagicMock,
    ) -> None:
        mock_services.orchestrator.run_verification.side_effect = SpoofDetectedError(
            "audio classified as spoof",
        )
        client = TestClient(_build_test_app(mock_services))

        response = client.post(
            "/api/v1/verify",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
            data={"enrollment_embedding": json.dumps([0.1] * 192)},
        )
        assert response.status_code == 403

    def test_error_response_structure(
        self, mock_services: MagicMock,
    ) -> None:
        mock_services.dsp.process.side_effect = AudioLoadError(
            "decode failed", detail="extra info",
        )
        client = TestClient(_build_test_app(mock_services))

        data = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", _dummy_wav_bytes(), "audio/wav")},
        ).json()
        assert "code" in data
        assert "message" in data
        assert data["detail"] == "extra info"
