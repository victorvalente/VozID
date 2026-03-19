"""Profile policy — semantic queries on the active configuration.

Translates raw settings into high-level policy questions such as
"is liveness required?" or "which anti-spoofing tiers are active?".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass(frozen=True, slots=True)
class ProfilePolicy:
    """Derived policy from application settings.

    Answers semantic questions about the active configuration so that
    callers don't need to interrogate multiple settings objects.
    """

    profile_name: str | None
    liveness_required: bool
    tier1_active: bool
    tier2_neural_active: bool
    tier2_challenge_active: bool
    tier3_active: bool
    template_protection_enabled: bool
    capture_security_enabled: bool
    require_attestation: bool

    @classmethod
    def from_settings(cls, settings: AppSettings) -> ProfilePolicy:
        """Derive a policy from the current settings.

        When a profile is active (B or C), liveness is considered
        required.  Without a profile, liveness is optional (only
        runs if a token is provided).
        """
        profile = settings.profile

        # Liveness is required for profiles B and C
        liveness_required = profile in ("B", "C")

        return cls(
            profile_name=profile,
            liveness_required=liveness_required,
            tier1_active=settings.anti_spoofing.tier1_enabled,
            tier2_neural_active=settings.anti_spoofing.tier2_neural_enabled,
            tier2_challenge_active=settings.anti_spoofing.tier2_challenge_enabled,
            tier3_active=settings.anti_spoofing.tier3_enabled,
            template_protection_enabled=settings.template_protection.enabled,
            capture_security_enabled=settings.capture_security.enabled,
            require_attestation=settings.capture_security.require_attestation,
        )
