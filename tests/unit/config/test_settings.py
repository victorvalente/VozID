"""Tests for settings classes and profile-aware get_settings()."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from config.settings import (
    AntiSpoofSettings,
    AppSettings,
    CaptureSecuritySettings,
    TemplateProtectionSettings,
    get_settings,
)


class TestNewSettingsClasses:
    """New settings classes have correct defaults."""

    def test_anti_spoof_defaults_disabled(self) -> None:
        s = AntiSpoofSettings()
        assert s.tier1_enabled is False
        assert s.tier2_neural_enabled is False
        assert s.tier2_challenge_enabled is False
        assert s.tier3_enabled is False

    def test_anti_spoof_thresholds(self) -> None:
        s = AntiSpoofSettings()
        assert s.tier1_threshold == 0.5
        assert s.tier2_threshold == 0.5

    def test_template_protection_defaults_disabled(self) -> None:
        s = TemplateProtectionSettings()
        assert s.enabled is False
        assert s.projection_dim == 512
        assert s.similarity_threshold == 0.65
        assert s.salt_length == 32

    def test_capture_security_defaults_disabled(self) -> None:
        s = CaptureSecuritySettings()
        assert s.enabled is False
        assert s.require_attestation is False
        assert s.environment_analysis_enabled is True


class TestAppSettingsExtended:
    """AppSettings includes new subsystem configs."""

    def test_default_no_profile(self) -> None:
        s = AppSettings()
        assert s.profile is None

    def test_subsystems_default_disabled(self) -> None:
        s = AppSettings()
        assert s.anti_spoofing.tier1_enabled is False
        assert s.template_protection.enabled is False
        assert s.capture_security.enabled is False

    def test_existing_settings_preserved(self) -> None:
        s = AppSettings()
        assert s.audio.target_sample_rate == 16_000
        assert s.biometrics.embedding_dim == 192
        assert s.liveness.challenge_ttl_sec == 60
        assert s.security.signing_algorithm == "ECDSA_P256"


class TestGetSettingsWithProfile:
    """get_settings() applies profile presets."""

    def test_no_profile_returns_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            # Ensure VOZID_PROFILE is not set
            os.environ.pop("VOZID_PROFILE", None)
            s = get_settings()
            assert s.profile is None
            assert s.anti_spoofing.tier1_enabled is False

    def test_profile_a_applies(self) -> None:
        with patch.dict(os.environ, {"VOZID_PROFILE": "A"}, clear=False):
            s = get_settings()
            assert s.profile == "A"
            assert s.anti_spoofing.tier1_enabled is True
            assert s.anti_spoofing.tier2_neural_enabled is False
            assert s.template_protection.enabled is False

    def test_profile_b_applies(self) -> None:
        with patch.dict(os.environ, {"VOZID_PROFILE": "B"}, clear=False):
            s = get_settings()
            assert s.profile == "B"
            assert s.anti_spoofing.tier1_enabled is True
            assert s.anti_spoofing.tier2_neural_enabled is True
            assert s.template_protection.enabled is True

    def test_profile_c_applies(self) -> None:
        with patch.dict(os.environ, {"VOZID_PROFILE": "C"}, clear=False):
            s = get_settings()
            assert s.profile == "C"
            assert s.anti_spoofing.tier3_enabled is True
            assert s.capture_security.require_attestation is True
            assert s.template_protection.similarity_threshold == 0.70

    def test_invalid_profile_raises(self) -> None:
        from vozid.common.exceptions import ProfileError

        with patch.dict(os.environ, {"VOZID_PROFILE": "INVALID"}, clear=False):
            with pytest.raises(ProfileError, match="Unknown profile"):
                get_settings()

    def test_env_var_overrides_profile(self) -> None:
        """Environment variables take precedence over profile preset values."""
        env = {
            "VOZID_PROFILE": "A",
            "VOZID_AS_TIER1_ENABLED": "false",
        }
        with patch.dict(os.environ, env, clear=False):
            s = get_settings()
            # Profile A sets tier1_enabled=True, but env var overrides to False
            assert s.anti_spoofing.tier1_enabled is False

    def test_default_no_profile_preserves_backward_compat(self) -> None:
        """Without a profile, all new subsystems are disabled — identical to v0.1."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VOZID_PROFILE", None)
            s = get_settings()
            assert s.anti_spoofing.tier1_enabled is False
            assert s.anti_spoofing.tier2_neural_enabled is False
            assert s.anti_spoofing.tier3_enabled is False
            assert s.template_protection.enabled is False
            assert s.capture_security.enabled is False
