"""Named configuration profiles for VozID deployment scenarios.

Each profile coherently controls all subsystems (anti-spoofing tiers,
template protection, capture security, liveness) so operators can
switch security posture with a single environment variable::

    VOZID_PROFILE=B  # Standard Enterprise

Profile A — **Low Friction**: Tier 1 only, no template protection,
    liveness optional.  Suitable for low-risk, high-throughput use cases.

Profile B — **Standard Enterprise**: Tiers 1 + 2, template protection
    enabled, crypto attestation preferred, liveness required.

Profile C — **Forensic Zero-Trust**: All tiers active, stricter
    thresholds, crypto attestation required, liveness required with
    shorter TTL and higher match threshold.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any


class ProfileName(enum.Enum):
    """Supported configuration profiles."""

    A = "A"
    B = "B"
    C = "C"


@dataclass(frozen=True, slots=True)
class ProfilePreset:
    """Per-subsystem override dictionaries applied when a profile is active.

    Each dict maps setting field names to their overridden values.
    Only the keys present in a dict are overridden — everything else
    keeps its default (or env-var) value.
    """

    anti_spoofing: dict[str, Any] = field(default_factory=dict)
    template_protection: dict[str, Any] = field(default_factory=dict)
    capture_security: dict[str, Any] = field(default_factory=dict)
    liveness: dict[str, Any] = field(default_factory=dict)


PROFILE_PRESETS: dict[ProfileName, ProfilePreset] = {
    # ---------------------------------------------------------------
    # Profile A — Low Friction
    # ---------------------------------------------------------------
    ProfileName.A: ProfilePreset(
        anti_spoofing={
            "tier1_enabled": True,
            "tier2_neural_enabled": False,
            "tier2_challenge_enabled": False,
            "tier3_enabled": False,
        },
        template_protection={
            "enabled": False,
        },
        capture_security={
            "enabled": True,
            "require_attestation": False,
            "environment_analysis_enabled": True,
        },
        liveness={},  # no liveness overrides — remains optional
    ),
    # ---------------------------------------------------------------
    # Profile B — Standard Enterprise
    # ---------------------------------------------------------------
    ProfileName.B: ProfilePreset(
        anti_spoofing={
            "tier1_enabled": True,
            "tier2_neural_enabled": True,
            "tier2_challenge_enabled": True,
            "tier3_enabled": False,
        },
        template_protection={
            "enabled": True,
            "projection_dim": 512,
            "similarity_threshold": 0.65,
        },
        capture_security={
            "enabled": True,
            "require_attestation": False,
            "environment_analysis_enabled": True,
        },
        liveness={
            "challenge_ttl_sec": 60,
            "min_match_ratio": 0.85,
        },
    ),
    # ---------------------------------------------------------------
    # Profile C — Forensic Zero-Trust
    # ---------------------------------------------------------------
    ProfileName.C: ProfilePreset(
        anti_spoofing={
            "tier1_enabled": True,
            "tier2_neural_enabled": True,
            "tier2_challenge_enabled": True,
            "tier3_enabled": True,
        },
        template_protection={
            "enabled": True,
            "projection_dim": 512,
            "similarity_threshold": 0.70,
        },
        capture_security={
            "enabled": True,
            "require_attestation": True,
            "environment_analysis_enabled": True,
        },
        liveness={
            "challenge_ttl_sec": 30,
            "min_match_ratio": 0.90,
        },
    ),
}
