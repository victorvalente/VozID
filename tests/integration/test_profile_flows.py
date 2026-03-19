"""Integration tests — per-profile (A/B/C) verification flows.

Validates that each configuration profile produces the expected
behaviour through the API, and that the default (no profile) behaves
identically to the pre-upgrade system.
"""

from __future__ import annotations

import base64
import json
import os

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config.settings import AppSettings, get_settings
from tests.conftest import make_wav_bytes
from tests.integration.test_api_flow import _IntegrationContainer
from vozid.api.dependencies import get_services
from vozid.api.routes import router, vozid_exception_handler
from vozid.common.exceptions import VozIDError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_client(settings: AppSettings) -> tuple[TestClient, _IntegrationContainer]:
    """Build a TestClient + container for the given settings."""
    container = _IntegrationContainer(settings)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.add_exception_handler(VozIDError, vozid_exception_handler)  # type: ignore[arg-type]
    app.dependency_overrides[get_services] = lambda: container
    return TestClient(app, raise_server_exceptions=False), container


# ---------------------------------------------------------------------------
# Default (no profile) — backward compatibility
# ---------------------------------------------------------------------------


class TestDefaultProfile:
    """No VOZID_PROFILE set → identical to pre-upgrade behaviour."""

    def test_default_enroll_returns_raw_embedding(self) -> None:
        settings = AppSettings(
            debug=True,
            liveness={"hmac_secret": "test-secret"},  # type: ignore[arg-type]
            security={"signing_algorithm": "ECDSA_P256"},  # type: ignore[arg-type]
        )
        client, _ = _build_client(settings)
        wav = make_wav_bytes(frequency=440.0, duration_sec=2.0)

        resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("test.wav", wav, "audio/wav")},
        )
        assert resp.status_code == 200
        data = resp.json()

        # Raw embedding should be present (no template protection)
        assert data["embedding"] is not None
        assert data["protected_template"] is None
        assert len(data["embedding"]) == 192

    def test_default_verify_without_liveness_succeeds(self) -> None:
        settings = AppSettings(
            debug=True,
            liveness={"hmac_secret": "test-secret"},  # type: ignore[arg-type]
            security={"signing_algorithm": "ECDSA_P256"},  # type: ignore[arg-type]
        )
        client, _ = _build_client(settings)
        wav = make_wav_bytes(frequency=440.0, duration_sec=2.0)

        # Enroll
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav, "audio/wav")},
        )
        embedding = enroll_resp.json()["embedding"]

        # Verify without liveness → should still pass
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav, "audio/wav")},
            data={"enrollment_embedding": json.dumps(embedding)},
        )
        assert verify_resp.status_code == 200
        data = verify_resp.json()
        assert data["decision"] == "ACCEPT"
        assert data["liveness"] is None
        assert data["profile"] is None


# ---------------------------------------------------------------------------
# Profile A — Low Friction
# ---------------------------------------------------------------------------


class TestProfileA:
    """Profile A: Tier 1 only, no template protection, liveness optional."""

    def test_profile_a_enroll_verify(self) -> None:
        from config.settings import (
            AudioSettings,
            BiometricsSettings,
            CaptureSecuritySettings,
            LivenessSettings,
            SecuritySettings,
        )

        # Profile A enables Tier 1 anti-spoofing, but since no real
        # classifier model is available in tests, we disable it here
        # and focus on testing the profile's other behaviors.
        settings = AppSettings(
            debug=True,
            profile="A",
            audio=AudioSettings(),
            biometrics=BiometricsSettings(embedding_dim=192),
            liveness=LivenessSettings(hmac_secret="profile-a-secret"),
            security=SecuritySettings(signing_algorithm="ECDSA_P256"),
            capture_security=CaptureSecuritySettings(
                enabled=True, require_attestation=False,
            ),
        )
        client, _ = _build_client(settings)
        wav = make_wav_bytes(frequency=440.0, duration_sec=2.0)

        # Enroll — raw embedding (no template protection in A)
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav, "audio/wav")},
        )
        assert enroll_resp.status_code == 200
        data = enroll_resp.json()
        assert data["embedding"] is not None
        assert data["protected_template"] is None

        # Verify without liveness (optional in A)
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav, "audio/wav")},
            data={"enrollment_embedding": json.dumps(data["embedding"])},
        )
        assert verify_resp.status_code == 200
        verify_data = verify_resp.json()
        assert verify_data["decision"] == "ACCEPT"
        assert verify_data["liveness"] is None


# ---------------------------------------------------------------------------
# Profile B — Standard Enterprise
# ---------------------------------------------------------------------------


class TestProfileB:
    """Profile B: template protection on, liveness required."""

    def test_profile_b_liveness_required_no_token_rejects(self) -> None:
        from config.settings import (
            AntiSpoofSettings,
            AudioSettings,
            BiometricsSettings,
            CaptureSecuritySettings,
            LivenessSettings,
            SecuritySettings,
            TemplateProtectionSettings,
        )

        settings = AppSettings(
            debug=True,
            profile="B",
            audio=AudioSettings(),
            biometrics=BiometricsSettings(embedding_dim=192),
            liveness=LivenessSettings(hmac_secret="profile-b-secret"),
            security=SecuritySettings(signing_algorithm="ECDSA_P256"),
            template_protection=TemplateProtectionSettings(
                enabled=True, projection_dim=256, similarity_threshold=0.55,
            ),
            capture_security=CaptureSecuritySettings(
                enabled=True, require_attestation=False,
            ),
        )
        client, container = _build_client(settings)
        wav = make_wav_bytes(frequency=440.0, duration_sec=2.0)

        # Enroll with template protection
        user_secret = base64.b64encode(b"profile-b-user-secret").decode()
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav, "audio/wav")},
            data={"user_secret": user_secret},
        )
        assert enroll_resp.status_code == 200
        protected_template = enroll_resp.json()["protected_template"]
        assert protected_template is not None

        # Verify without liveness token → should REJECT (liveness required in B)
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(protected_template),
                "user_secret": user_secret,
            },
        )
        assert verify_resp.status_code == 200
        verify_data = verify_resp.json()
        assert verify_data["decision"] == "REJECT"

    def test_profile_b_with_liveness_accepts(self) -> None:
        from config.settings import (
            AudioSettings,
            BiometricsSettings,
            CaptureSecuritySettings,
            LivenessSettings,
            SecuritySettings,
            TemplateProtectionSettings,
        )

        settings = AppSettings(
            debug=True,
            profile="B",
            audio=AudioSettings(),
            biometrics=BiometricsSettings(embedding_dim=192),
            liveness=LivenessSettings(hmac_secret="profile-b-secret"),
            security=SecuritySettings(signing_algorithm="ECDSA_P256"),
            template_protection=TemplateProtectionSettings(
                enabled=True, projection_dim=256, similarity_threshold=0.55,
            ),
            capture_security=CaptureSecuritySettings(
                enabled=True, require_attestation=False,
            ),
        )
        client, container = _build_client(settings)
        wav = make_wav_bytes(frequency=440.0, duration_sec=2.0)
        user_secret = base64.b64encode(b"profile-b-user-secret").decode()

        # Enroll with template protection
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav, "audio/wav")},
            data={"user_secret": user_secret},
        )
        protected_template = enroll_resp.json()["protected_template"]

        # Get liveness challenge
        challenge_resp = client.post("/api/v1/liveness/challenge")
        assert challenge_resp.status_code == 201
        challenge_data = challenge_resp.json()

        # Set fake whisper to return correct text
        container._fake_whisper.next_transcription = challenge_data["display_text"]

        # Verify with liveness token + template protection
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(protected_template),
                "user_secret": user_secret,
                "liveness_token": challenge_data["token"],
            },
        )
        assert verify_resp.status_code == 200
        verify_data = verify_resp.json()
        assert verify_data["decision"] == "ACCEPT"
        assert verify_data["liveness"] is not None
        assert verify_data["liveness"]["outcome"] == "PASS"


# ---------------------------------------------------------------------------
# Profile C — Forensic Zero-Trust
# ---------------------------------------------------------------------------


class TestProfileC:
    """Profile C: all subsystems active, strictest settings."""

    def test_profile_c_attestation_stub_with_token_rejects(self) -> None:
        """Profile C requires attestation. Stub always returns invalid → 403."""
        from config.settings import (
            AudioSettings,
            BiometricsSettings,
            CaptureSecuritySettings,
            LivenessSettings,
            SecuritySettings,
            TemplateProtectionSettings,
        )

        settings = AppSettings(
            debug=True,
            profile="C",
            audio=AudioSettings(),
            biometrics=BiometricsSettings(embedding_dim=192),
            liveness=LivenessSettings(hmac_secret="profile-c-secret"),
            security=SecuritySettings(signing_algorithm="ECDSA_P256"),
            template_protection=TemplateProtectionSettings(
                enabled=True, projection_dim=256, similarity_threshold=0.55,
            ),
            capture_security=CaptureSecuritySettings(
                enabled=True, require_attestation=True,
            ),
        )
        client, _ = _build_client(settings)
        wav = make_wav_bytes(frequency=440.0, duration_sec=2.0)

        # Enroll
        enroll_resp = client.post(
            "/api/v1/enroll",
            files={"audio": ("enroll.wav", wav, "audio/wav")},
        )
        embedding = enroll_resp.json()["embedding"]

        # Verify with attestation token (stub returns invalid → REJECTED → 403)
        verify_resp = client.post(
            "/api/v1/verify",
            files={"audio": ("probe.wav", wav, "audio/wav")},
            data={
                "enrollment_embedding": json.dumps(embedding),
                "attestation_token": "fake-token",
                "attestation_platform": "GOOGLE_PLAY_INTEGRITY",
            },
        )
        assert verify_resp.status_code == 403
