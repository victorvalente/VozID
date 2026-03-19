"""Integration tests — template protection enroll → verify flow.

Validates that the BioHash template protection pipeline works
end-to-end through the API: enroll with a user_secret produces
a protected template (no raw embedding), and verify with the same
secret passes biometric comparison in the Hamming domain.
"""

from __future__ import annotations

import base64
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
    TemplateProtectionSettings,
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
def template_settings() -> AppSettings:
    """Settings with template protection enabled."""
    return AppSettings(
        debug=True,
        audio=AudioSettings(),
        biometrics=BiometricsSettings(embedding_dim=192),
        liveness=LivenessSettings(
            hmac_secret="template-test-secret",
            challenge_type="DIGIT_SEQUENCE",
        ),
        security=SecuritySettings(signing_algorithm="ECDSA_P256"),
        template_protection=TemplateProtectionSettings(
            enabled=True,
            projection_dim=256,
            similarity_threshold=0.55,
        ),
    )


@pytest.fixture()
def container(template_settings: AppSettings) -> _IntegrationContainer:
    return _IntegrationContainer(template_settings)


@pytest.fixture()
def client(container: _IntegrationContainer) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.add_exception_handler(VozIDError, vozid_exception_handler)  # type: ignore[arg-type]
    app.dependency_overrides[get_services] = lambda: container
    return TestClient(app)


@pytest.fixture()
def user_secret() -> str:
    """Base64-encoded user secret."""
    return base64.b64encode(b"test-user-secret-key-123").decode()


@pytest.fixture()
def wav_bytes() -> bytes:
    return make_wav_bytes(frequency=440.0, duration_sec=2.0)


# ---------------------------------------------------------------------------
# Enroll with template protection
# ---------------------------------------------------------------------------


class TestTemplateProtectedEnroll:
    """Enrollment with template protection returns a protected template."""

    def test_enroll_with_secret_returns_protected_template(
        self, client: TestClient, wav_bytes: bytes, user_secret: str,
    ) -> None:
        response = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
            data={"user_secret": user_secret},
        )
        assert response.status_code == 200
        data = response.json()

        # Raw embedding should be None when template protection is on
        assert data["embedding"] is None
        # Protected template should be present
        assert data["protected_template"] is not None
        tpl = data["protected_template"]
        assert "template_hash" in tpl
        assert "binary_template" in tpl
        assert tpl["projection_dim"] == 256
        assert tpl["version"] == "V1"
        assert tpl["audio_sha256"] == data["audio_sha256"]

    def test_enroll_without_secret_returns_raw_embedding(
        self, client: TestClient, wav_bytes: bytes,
    ) -> None:
        """Even with protection enabled, no secret → raw embedding returned."""
        response = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
        )
        assert response.status_code == 200
        data = response.json()

        assert data["embedding"] is not None
        assert data["protected_template"] is None


# ---------------------------------------------------------------------------
# Enroll → Verify with template protection
# ---------------------------------------------------------------------------


class TestTemplateProtectedVerify:
    """End-to-end: enroll with secret → verify with same secret."""

    def test_same_audio_same_secret_accepts(
        self, client: TestClient, wav_bytes: bytes, user_secret: str,
    ) -> None:
        # Step 1: Enroll with template protection
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
            data={"user_secret": user_secret},
        )
        assert enroll_resp.status_code == 200
        protected_template = enroll_resp.json()["protected_template"]

        # Step 2: Verify with the same audio and secret
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(protected_template),
                "user_secret": user_secret,
            },
        )
        assert verify_resp.status_code == 200
        data = verify_resp.json()

        # Same audio + same secret → identical template → score 1.0
        assert data["decision"] == "ACCEPT"
        assert data["score"] >= 0.55  # above the threshold

    def test_different_secret_rejects(
        self, client: TestClient, wav_bytes: bytes, user_secret: str,
    ) -> None:
        """Different user_secret → different projection → reject."""
        # Enroll
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
            data={"user_secret": user_secret},
        )
        protected_template = enroll_resp.json()["protected_template"]

        # Verify with a different secret
        different_secret = base64.b64encode(b"totally-different-secret").decode()
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav_bytes, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(protected_template),
                "user_secret": different_secret,
            },
        )
        assert verify_resp.status_code == 200
        data = verify_resp.json()

        # Different secret → different projection → low score → reject
        assert data["decision"] == "REJECT"

    def test_receipt_includes_template_evidence(
        self, client: TestClient, wav_bytes: bytes, user_secret: str,
    ) -> None:
        """Enroll receipt evidence should note template protection is active."""
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav_bytes, "audio/wav")},
            data={"user_secret": user_secret},
        )
        data = enroll_resp.json()
        receipt = data["receipt"]

        assert receipt is not None
        assert receipt["event"] == "ENROLL"
        assert receipt["evidence"]["template_protected"] is True
