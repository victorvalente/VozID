"""Integration tests — capture security in the API flow.

Validates that the capture security subsystem (environment analysis +
attestation stubs) integrates correctly with the verification
orchestrator and API layer.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config.settings import (
    AppSettings,
    AudioSettings,
    BiometricsSettings,
    CaptureSecuritySettings,
    LivenessSettings,
    SecuritySettings,
)
from tests.conftest import make_wav_bytes
from tests.integration.test_api_flow import _IntegrationContainer
from vozid.api.dependencies import get_services
from vozid.api.routes import router, vozid_exception_handler
from vozid.common.exceptions import VozIDError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def capture_settings() -> AppSettings:
    """Settings with capture security enabled, attestation not required."""
    return AppSettings(
        debug=True,
        audio=AudioSettings(),
        biometrics=BiometricsSettings(embedding_dim=192),
        liveness=LivenessSettings(
            hmac_secret="capture-test-secret",
            challenge_type="DIGIT_SEQUENCE",
        ),
        security=SecuritySettings(signing_algorithm="ECDSA_P256"),
        capture_security=CaptureSecuritySettings(
            enabled=True,
            require_attestation=False,
            environment_analysis_enabled=True,
        ),
    )


@pytest.fixture()
def capture_required_settings() -> AppSettings:
    """Settings with capture security enabled AND attestation required."""
    return AppSettings(
        debug=True,
        audio=AudioSettings(),
        biometrics=BiometricsSettings(embedding_dim=192),
        liveness=LivenessSettings(
            hmac_secret="capture-test-secret",
            challenge_type="DIGIT_SEQUENCE",
        ),
        security=SecuritySettings(signing_algorithm="ECDSA_P256"),
        capture_security=CaptureSecuritySettings(
            enabled=True,
            require_attestation=True,
            environment_analysis_enabled=True,
        ),
    )


@pytest.fixture()
def container(capture_settings: AppSettings) -> _IntegrationContainer:
    return _IntegrationContainer(capture_settings)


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
# Capture security (environment only, attestation not required)
# ---------------------------------------------------------------------------


class TestCaptureSecurityFlow:
    """Verify that capture security runs during verification."""

    def test_verify_succeeds_without_attestation(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        """When attestation is not required, verify should still pass."""
        # Enroll
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        assert enroll_resp.status_code == 200
        embedding = enroll_resp.json()["embedding"]

        # Verify
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={"enrollment_embedding": json.dumps(embedding)},
        )
        assert verify_resp.status_code == 200
        data = verify_resp.json()

        assert data["decision"] == "ACCEPT"
        # Receipt should be present (capture evidence is in it)
        assert data["receipt"] is not None


# ---------------------------------------------------------------------------
# Capture security (attestation required + stub returns invalid)
# ---------------------------------------------------------------------------


class TestCaptureAttestationRequired:
    """When attestation is required and stub returns invalid → 403."""

    def test_attestation_required_with_invalid_stub_rejects(
        self, capture_required_settings: AppSettings,
    ) -> None:
        """Attestation stubs always return invalid → should raise 403."""
        container = _IntegrationContainer(capture_required_settings)
        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        app.add_exception_handler(VozIDError, vozid_exception_handler)  # type: ignore[arg-type]
        app.dependency_overrides[get_services] = lambda: container
        client = TestClient(app, raise_server_exceptions=False)

        wav_bytes = make_wav_bytes(frequency=440.0, duration_sec=2.0)

        # Enroll first
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        embedding = enroll_resp.json()["embedding"]

        # Verify with an attestation token (stub returns invalid → REJECTED)
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(embedding),
                "attestation_token": "fake-apple-token",
                "attestation_platform": "APPLE_APP_ATTEST",
            },
        )
        assert verify_resp.status_code == 403
        assert verify_resp.json()["code"] == "CAPTURE_ATTESTATION_ERROR"

    def test_no_attestation_token_plausible_passes(
        self, capture_required_settings: AppSettings,
    ) -> None:
        """No attestation token → environment-only verdict (PLAUSIBLE).

        PLAUSIBLE is not REJECTED, so even with require_attestation=True
        the orchestrator only rejects REJECTED verdicts.
        """
        container = _IntegrationContainer(capture_required_settings)
        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        app.add_exception_handler(VozIDError, vozid_exception_handler)  # type: ignore[arg-type]
        app.dependency_overrides[get_services] = lambda: container
        client = TestClient(app)

        wav_bytes = make_wav_bytes(frequency=440.0, duration_sec=2.0)

        # Enroll
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        embedding = enroll_resp.json()["embedding"]

        # Verify without attestation token → no attestation check runs
        # Environment-only → PLAUSIBLE → not REJECTED → passes
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={"enrollment_embedding": json.dumps(embedding)},
        )
        assert verify_resp.status_code == 200
        assert verify_resp.json()["decision"] == "ACCEPT"
