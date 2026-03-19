"""Tests for configuration profiles."""

from __future__ import annotations

import pytest

from config.profiles import PROFILE_PRESETS, ProfileName, ProfilePreset


class TestProfileName:
    """ProfileName enum values."""

    def test_all_profiles_defined(self) -> None:
        assert set(ProfileName) == {ProfileName.A, ProfileName.B, ProfileName.C}

    def test_profile_values(self) -> None:
        assert ProfileName.A.value == "A"
        assert ProfileName.B.value == "B"
        assert ProfileName.C.value == "C"

    def test_from_string(self) -> None:
        assert ProfileName("A") is ProfileName.A
        assert ProfileName("B") is ProfileName.B
        assert ProfileName("C") is ProfileName.C

    def test_invalid_profile_raises(self) -> None:
        with pytest.raises(ValueError):
            ProfileName("INVALID")


class TestProfilePreset:
    """ProfilePreset dataclass."""

    def test_frozen(self) -> None:
        preset = ProfilePreset()
        with pytest.raises(AttributeError):
            preset.anti_spoofing = {}  # type: ignore[misc]

    def test_default_empty_dicts(self) -> None:
        preset = ProfilePreset()
        assert preset.anti_spoofing == {}
        assert preset.template_protection == {}
        assert preset.capture_security == {}
        assert preset.liveness == {}


class TestProfilePresets:
    """PROFILE_PRESETS mapping has correct overrides for each profile."""

    def test_all_profiles_have_presets(self) -> None:
        for name in ProfileName:
            assert name in PROFILE_PRESETS

    # -- Profile A --

    def test_profile_a_tier1_only(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.A]
        assert preset.anti_spoofing["tier1_enabled"] is True
        assert preset.anti_spoofing["tier2_neural_enabled"] is False
        assert preset.anti_spoofing["tier2_challenge_enabled"] is False
        assert preset.anti_spoofing["tier3_enabled"] is False

    def test_profile_a_no_template_protection(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.A]
        assert preset.template_protection["enabled"] is False

    def test_profile_a_no_attestation_required(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.A]
        assert preset.capture_security["require_attestation"] is False

    def test_profile_a_liveness_optional(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.A]
        # No liveness overrides means it stays optional (default behavior)
        assert preset.liveness == {}

    # -- Profile B --

    def test_profile_b_tier1_and_tier2(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.B]
        assert preset.anti_spoofing["tier1_enabled"] is True
        assert preset.anti_spoofing["tier2_neural_enabled"] is True
        assert preset.anti_spoofing["tier2_challenge_enabled"] is True
        assert preset.anti_spoofing["tier3_enabled"] is False

    def test_profile_b_template_protection_enabled(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.B]
        assert preset.template_protection["enabled"] is True
        assert preset.template_protection["projection_dim"] == 512
        assert preset.template_protection["similarity_threshold"] == 0.65

    def test_profile_b_liveness_required(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.B]
        assert preset.liveness["challenge_ttl_sec"] == 60
        assert preset.liveness["min_match_ratio"] == 0.85

    # -- Profile C --

    def test_profile_c_all_tiers(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.C]
        assert preset.anti_spoofing["tier1_enabled"] is True
        assert preset.anti_spoofing["tier2_neural_enabled"] is True
        assert preset.anti_spoofing["tier2_challenge_enabled"] is True
        assert preset.anti_spoofing["tier3_enabled"] is True

    def test_profile_c_stricter_template_protection(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.C]
        assert preset.template_protection["enabled"] is True
        assert preset.template_protection["similarity_threshold"] == 0.70

    def test_profile_c_requires_attestation(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.C]
        assert preset.capture_security["require_attestation"] is True

    def test_profile_c_stricter_liveness(self) -> None:
        preset = PROFILE_PRESETS[ProfileName.C]
        assert preset.liveness["challenge_ttl_sec"] == 30
        assert preset.liveness["min_match_ratio"] == 0.90

    def test_profile_c_stricter_than_b(self) -> None:
        b = PROFILE_PRESETS[ProfileName.B]
        c = PROFILE_PRESETS[ProfileName.C]
        assert c.liveness["challenge_ttl_sec"] < b.liveness["challenge_ttl_sec"]
        assert c.liveness["min_match_ratio"] > b.liveness["min_match_ratio"]
        assert (
            c.template_protection["similarity_threshold"]
            > b.template_protection["similarity_threshold"]
        )
