"""Test Runner page — manual Enroll / Verify / Liveness testing."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import streamlit as st

from portal.components.audio_upload import render_audio_upload
from portal.components.score_gauge import render_score_gauge
from portal.components.subsystem_table import render_subsystem_table
from portal.session import (
    append_result,
    get_active_challenge,
    get_enrollment,
    list_enrollments,
    set_active_challenge,
    store_enrollment,
)

if TYPE_CHECKING:
    from vozid.api.dependencies import ServiceContainer


# ------------------------------------------------------------------
# Enroll flow
# ------------------------------------------------------------------

def _run_enroll(services: ServiceContainer) -> None:
    st.subheader("Enroll Speaker")

    label = st.text_input("Enrollment label", placeholder="e.g. speaker_alice")
    upload = render_audio_upload("Upload enrollment audio", key="enroll_audio")

    if st.button("Enroll", disabled=not (label and upload)):
        raw_bytes, _ = upload
        t0 = time.perf_counter()
        try:
            processed = services.dsp.process(raw_bytes)
            embedding = services.encoder.extract_embedding(processed)
            receipt = services.security.build_audit_receipt(
                audio_sha256=processed.sha256_hex,
                event="ENROLL",
                evidence={
                    "embedding_dim": embedding.embedding_dim,
                    "model_source": embedding.model_source,
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000

            store_enrollment(label, embedding.to_list(), raw_bytes)

            st.success(f"Enrolled **{label}** successfully.")

            cols = st.columns(4)
            cols[0].metric("Embedding dim", embedding.embedding_dim)
            cols[1].metric("Duration", f"{processed.duration_sec:.2f}s")
            cols[2].metric("Speech ratio", f"{processed.speech_ratio:.1%}")
            cols[3].metric("Latency", f"{latency_ms:.0f} ms")

            st.code(f"SHA-256: {processed.sha256_hex}", language="text")

            with st.expander("Audit Receipt"):
                st.json(json.loads(receipt.to_json()))

            append_result(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "operation": "ENROLL",
                    "audio_sha256": processed.sha256_hex,
                    "duration_sec": processed.duration_sec,
                    "speech_ratio": processed.speech_ratio,
                    "decision": None,
                    "biometric_score": None,
                    "biometric_raw_score": None,
                    "biometric_threshold": None,
                    "liveness_outcome": None,
                    "subsystem_results": [],
                    "profile": services.policy.profile_name,
                    "error": None,
                    "latency_ms": latency_ms,
                }
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            st.error(f"Enrollment failed: {exc}")
            append_result(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "operation": "ENROLL",
                    "audio_sha256": "",
                    "duration_sec": 0,
                    "speech_ratio": 0,
                    "decision": None,
                    "biometric_score": None,
                    "biometric_raw_score": None,
                    "biometric_threshold": None,
                    "liveness_outcome": None,
                    "subsystem_results": [],
                    "profile": services.policy.profile_name,
                    "error": str(exc),
                    "latency_ms": latency_ms,
                }
            )


# ------------------------------------------------------------------
# Verify flow
# ------------------------------------------------------------------

def _run_verify(services: ServiceContainer) -> None:
    st.subheader("Verify Speaker")

    enrollments = list_enrollments()
    if not enrollments:
        st.warning("No enrollments in session. Enroll a speaker first.")
        return

    selected_label = st.selectbox("Select enrollment", enrollments)
    upload = render_audio_upload("Upload probe audio", key="verify_audio")

    use_liveness = st.checkbox("Include liveness challenge", value=False)
    liveness_token: str | None = None

    if use_liveness:
        challenge = get_active_challenge()
        if challenge:
            st.info(f'Challenge text: **"{challenge["display_text"]}"**')
            remaining = challenge["expires_at"] - time.time()
            if remaining > 0:
                st.caption(f"Expires in {remaining:.0f}s")
            else:
                st.warning("Challenge has expired. Generate a new one.")
            liveness_token = challenge["token"]
        else:
            st.warning("No active challenge. Generate one in the Liveness tab first.")

    if st.button("Verify", disabled=not upload):
        raw_bytes, _ = upload
        embedding_list = get_enrollment(selected_label)
        enrollment_json = json.dumps(embedding_list)

        t0 = time.perf_counter()
        try:
            outcome = services.orchestrator.run_verification(
                raw_bytes=raw_bytes,
                enrollment_data=enrollment_json,
                liveness_token=liveness_token,
            )
            latency_ms = (time.perf_counter() - t0) * 1000

            # Decision banner
            if outcome.overall_passed:
                st.success(f"Decision: **{outcome.overall_decision}**")
            else:
                st.error(f"Decision: **{outcome.overall_decision}**")

            # Score gauge
            render_score_gauge(
                score=outcome.biometric_score,
                threshold=outcome.biometric_threshold,
                raw_score=outcome.biometric_raw_score,
            )

            st.metric("Latency", f"{latency_ms:.0f} ms")

            # Subsystem results
            st.markdown("**Subsystem Results**")
            render_subsystem_table(outcome.subsystem_results)

            if outcome.receipt:
                with st.expander("Audit Receipt"):
                    st.json(json.loads(outcome.receipt.to_json()))

            append_result(
                {
                    "timestamp": outcome.timestamp,
                    "operation": "VERIFY",
                    "audio_sha256": outcome.audio_sha256,
                    "duration_sec": 0,
                    "speech_ratio": 0,
                    "decision": outcome.overall_decision,
                    "biometric_score": outcome.biometric_score,
                    "biometric_raw_score": outcome.biometric_raw_score,
                    "biometric_threshold": outcome.biometric_threshold,
                    "liveness_outcome": outcome.liveness_outcome,
                    "subsystem_results": [
                        {
                            "subsystem": r.subsystem,
                            "passed": r.passed,
                            "confidence": r.confidence,
                            "skipped": r.skipped,
                            "error": r.error,
                        }
                        for r in outcome.subsystem_results
                    ],
                    "profile": outcome.profile_name,
                    "error": None,
                    "latency_ms": latency_ms,
                }
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            st.error(f"Verification failed: {exc}")
            append_result(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "operation": "VERIFY",
                    "audio_sha256": "",
                    "duration_sec": 0,
                    "speech_ratio": 0,
                    "decision": "REJECT",
                    "biometric_score": None,
                    "biometric_raw_score": None,
                    "biometric_threshold": None,
                    "liveness_outcome": None,
                    "subsystem_results": [],
                    "profile": services.policy.profile_name,
                    "error": str(exc),
                    "latency_ms": latency_ms,
                }
            )


# ------------------------------------------------------------------
# Liveness flow
# ------------------------------------------------------------------

def _run_liveness(services: ServiceContainer) -> None:
    st.subheader("Liveness Challenge")

    if st.button("Generate Challenge"):
        challenge = services.liveness.generate_challenge()
        set_active_challenge(
            {
                "display_text": challenge.display_text,
                "expected_normalised": challenge.expected_normalised,
                "token": challenge.token,
                "challenge_type": challenge.challenge_type.value,
                "created_at": challenge.created_at,
                "expires_at": challenge.expires_at,
            }
        )

    challenge_dict = get_active_challenge()
    if challenge_dict:
        st.info(f'Say: **"{challenge_dict["display_text"]}"**')
        remaining = challenge_dict["expires_at"] - time.time()
        if remaining > 0:
            st.caption(f"Expires in {remaining:.0f}s | Type: {challenge_dict['challenge_type']}")
        else:
            st.warning("Challenge expired. Generate a new one.")

        upload = render_audio_upload("Upload spoken response", key="liveness_audio")

        if st.button("Verify Response", disabled=not upload):
            raw_bytes, _ = upload
            t0 = time.perf_counter()
            try:
                processed = services.dsp.process(raw_bytes)
                result = services.liveness.verify_challenge(
                    processed, challenge_dict["token"]
                )
                latency_ms = (time.perf_counter() - t0) * 1000

                if result.outcome.value == "PASS":
                    st.success(f"Liveness: **{result.outcome.value}**")
                else:
                    st.error(f"Liveness: **{result.outcome.value}**")

                cols = st.columns(3)
                cols[0].metric("Match ratio", f"{result.match_ratio:.2%}")
                cols[1].metric("Threshold", f"{result.threshold:.2%}")
                cols[2].metric("Latency", f"{latency_ms:.0f} ms")

                with st.expander("Transcription details"):
                    st.markdown(f"**Transcribed:** {result.transcription.raw_text}")
                    st.markdown(f"**Normalised:** {result.transcription.normalised_text}")
                    st.markdown(f"**Expected:** {result.expected_text}")
                    st.markdown(f"**Language:** {result.transcription.language}")

                append_result(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "operation": "LIVENESS",
                        "audio_sha256": processed.sha256_hex,
                        "duration_sec": processed.duration_sec,
                        "speech_ratio": processed.speech_ratio,
                        "decision": None,
                        "biometric_score": None,
                        "biometric_raw_score": None,
                        "biometric_threshold": None,
                        "liveness_outcome": result.outcome.value,
                        "subsystem_results": [],
                        "profile": services.policy.profile_name,
                        "error": None,
                        "latency_ms": latency_ms,
                    }
                )

            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000
                st.error(f"Liveness check failed: {exc}")
                append_result(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "operation": "LIVENESS",
                        "audio_sha256": "",
                        "duration_sec": 0,
                        "speech_ratio": 0,
                        "decision": None,
                        "biometric_score": None,
                        "biometric_raw_score": None,
                        "biometric_threshold": None,
                        "liveness_outcome": "ERROR",
                        "subsystem_results": [],
                        "profile": services.policy.profile_name,
                        "error": str(exc),
                        "latency_ms": latency_ms,
                    }
                )
    else:
        st.caption("Click **Generate Challenge** to start.")


# ------------------------------------------------------------------
# Page render
# ------------------------------------------------------------------

def render(services: ServiceContainer) -> None:
    st.header("Test Runner")

    operation = st.radio(
        "Operation",
        ["Enroll", "Verify", "Liveness Challenge"],
        horizontal=True,
    )

    st.divider()

    if operation == "Enroll":
        _run_enroll(services)
    elif operation == "Verify":
        _run_verify(services)
    else:
        _run_liveness(services)
