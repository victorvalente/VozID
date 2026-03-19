"""Tests for ProfilePolicy derivation."""

from __future__ import annotations

from config.settings import AppSettings
from vozid.core.policy import ProfilePolicy


class TestProfilePolicyFromSettings:
    def test_no_profile_defaults(self) -> None:
        settings = AppSettings()
        policy = ProfilePolicy.from_settings(settings)

        assert policy.profile_name is None
        assert policy.liveness_required is False
        assert policy.tier1_active is False
        assert policy.tier2_neural_active is False
        assert policy.tier2_challenge_active is False
        assert policy.tier3_active is False
        assert policy.template_protection_enabled is False
        assert policy.capture_security_enabled is False
        assert policy.require_attestation is False

    def test_profile_b_liveness_required(self) -> None:
        settings = AppSettings(profile="B")
        policy = ProfilePolicy.from_settings(settings)
        assert policy.liveness_required is True

    def test_profile_c_liveness_required(self) -> None:
        settings = AppSettings(profile="C")
        policy = ProfilePolicy.from_settings(settings)
        assert policy.liveness_required is True

    def test_profile_a_liveness_optional(self) -> None:
        settings = AppSettings(profile="A")
        policy = ProfilePolicy.from_settings(settings)
        assert policy.liveness_required is False

    def test_tiers_reflect_settings(self) -> None:
        from config.settings import AntiSpoofSettings

        settings = AppSettings(
            anti_spoofing=AntiSpoofSettings(
                tier1_enabled=True,
                tier2_neural_enabled=True,
                tier3_enabled=True,
            ),
        )
        policy = ProfilePolicy.from_settings(settings)
        assert policy.tier1_active is True
        assert policy.tier2_neural_active is True
        assert policy.tier3_active is True

    def test_template_protection_reflects_settings(self) -> None:
        from config.settings import TemplateProtectionSettings

        settings = AppSettings(
            template_protection=TemplateProtectionSettings(enabled=True),
        )
        policy = ProfilePolicy.from_settings(settings)
        assert policy.template_protection_enabled is True

    def test_capture_security_reflects_settings(self) -> None:
        from config.settings import CaptureSecuritySettings

        settings = AppSettings(
            capture_security=CaptureSecuritySettings(
                enabled=True, require_attestation=True,
            ),
        )
        policy = ProfilePolicy.from_settings(settings)
        assert policy.capture_security_enabled is True
        assert policy.require_attestation is True

    def test_frozen(self) -> None:
        settings = AppSettings()
        policy = ProfilePolicy.from_settings(settings)
        import pytest

        with pytest.raises(AttributeError):
            policy.liveness_required = True  # type: ignore[misc]
