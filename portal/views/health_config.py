"""Health & Configuration page.

Shows system health (model loading status, signing capability), active
profile policy, and a read-only view of every settings subsection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from vozid.api.dependencies import ServiceContainer


def _mask(value: str, visible: int = 4) -> str:
    """Mask a secret, showing only the last *visible* characters."""
    if not value or len(value) <= visible:
        return "****"
    return "*" * (len(value) - visible) + value[-visible:]


def render(services: ServiceContainer) -> None:
    st.header("Health & Configuration")

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    st.subheader("System Health")
    cols = st.columns(4)
    cols[0].metric("Status", "Online")
    cols[1].metric("ECAPA-TDNN", "Loaded" if services.encoder.is_loaded else "Not loaded")
    cols[2].metric("Whisper", "Loaded" if services.liveness.is_loaded else "Not loaded")
    cols[3].metric("Signing", "Ready" if services.security.can_sign else "Unavailable")

    st.divider()

    # ------------------------------------------------------------------
    # Active profile
    # ------------------------------------------------------------------
    st.subheader("Active Profile")
    policy = services.policy
    profile_name = policy.profile_name or "Default (no profile)"
    st.markdown(f"**Profile:** {profile_name}")

    policy_cols = st.columns(4)
    policy_cols[0].metric("Liveness required", "Yes" if policy.liveness_required else "No")

    active_tiers = []
    if policy.tier1_active:
        active_tiers.append("Tier 1")
    if policy.tier2_neural_active:
        active_tiers.append("Tier 2 Neural")
    if policy.tier2_challenge_active:
        active_tiers.append("Tier 2 Challenge")
    if policy.tier3_active:
        active_tiers.append("Tier 3")
    policy_cols[1].metric("Anti-spoof tiers", ", ".join(active_tiers) if active_tiers else "None")

    policy_cols[2].metric("Template protection", "On" if policy.template_protection_enabled else "Off")
    policy_cols[3].metric("Capture security", "On" if policy.capture_security_enabled else "Off")

    if policy.require_attestation:
        st.info("Attestation is **required** for this profile.")

    st.divider()

    # ------------------------------------------------------------------
    # Settings overview
    # ------------------------------------------------------------------
    st.subheader("Settings")
    settings = services.settings

    with st.expander("Audio"):
        st.json(settings.audio.model_dump())

    with st.expander("Biometrics"):
        st.json(settings.biometrics.model_dump())

    with st.expander("Liveness"):
        data = settings.liveness.model_dump()
        data["hmac_secret"] = _mask(data.get("hmac_secret", ""))
        st.json(data)

    with st.expander("Security"):
        data = settings.security.model_dump()
        for key in ("private_key_pem", "public_key_pem"):
            if data.get(key):
                data[key] = _mask(data[key])
        st.json(data)

    with st.expander("Anti-Spoofing"):
        st.json(settings.anti_spoofing.model_dump())

    with st.expander("Template Protection"):
        st.json(settings.template_protection.model_dump())

    with st.expander("Capture Security"):
        st.json(settings.capture_security.model_dump())
