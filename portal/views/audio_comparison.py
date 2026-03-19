"""Audio Comparison page — side-by-side spectrograms and verification."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import streamlit as st

from portal.components.audio_upload import render_audio_upload
from portal.components.score_gauge import render_score_gauge
from portal.components.spectrogram import (
    render_mel_spectrogram,
    render_waveform,
    render_waveform_overlay,
)
from portal.components.subsystem_table import render_subsystem_table
from portal.session import (
    append_result,
    get_enrollment,
    get_enrollment_audio,
    list_enrollments,
)

if TYPE_CHECKING:
    from vozid.api.dependencies import ServiceContainer


def render(services: ServiceContainer) -> None:
    st.header("Audio Comparison")

    col_left, col_right = st.columns(2)

    # ------------------------------------------------------------------
    # Left column — enrollment / reference audio
    # ------------------------------------------------------------------
    with col_left:
        st.subheader("Reference Audio")
        enrollments = list_enrollments()

        source = st.radio(
            "Source",
            ["From enrollment cache", "Upload new"],
            key="ref_source",
            horizontal=True,
        )

        ref_bytes: bytes | None = None
        ref_label = "Reference"

        if source == "From enrollment cache" and enrollments:
            ref_label = st.selectbox("Select enrollment", enrollments, key="ref_enroll")
            ref_bytes = get_enrollment_audio(ref_label)
            if ref_bytes:
                st.audio(ref_bytes)
                st.caption(f"Cached audio for **{ref_label}** ({len(ref_bytes) / 1024:.1f} KiB)")
            else:
                st.warning("No cached audio for this enrollment.")
        elif source == "From enrollment cache" and not enrollments:
            st.info("No enrollments cached yet.")
        else:
            upload = render_audio_upload("Upload reference audio", key="ref_upload")
            if upload:
                ref_bytes, uploaded = upload
                ref_label = uploaded.name

    # ------------------------------------------------------------------
    # Right column — probe audio
    # ------------------------------------------------------------------
    with col_right:
        st.subheader("Probe Audio")
        probe_upload = render_audio_upload("Upload probe audio", key="probe_upload")
        probe_bytes: bytes | None = None
        if probe_upload:
            probe_bytes, _ = probe_upload

    # ------------------------------------------------------------------
    # Spectrograms
    # ------------------------------------------------------------------
    if ref_bytes or probe_bytes:
        st.divider()

        viz_type = st.radio(
            "Visualisation",
            ["Mel Spectrogram", "Waveform", "Both"],
            horizontal=True,
        )

        ref_processed = None
        probe_processed = None

        try:
            if ref_bytes:
                ref_processed = services.dsp.process(ref_bytes)
            if probe_bytes:
                probe_processed = services.dsp.process(probe_bytes)
        except Exception as exc:
            st.error(f"DSP processing failed: {exc}")
            return

        spec_left, spec_right = st.columns(2)

        if ref_processed:
            with spec_left:
                if viz_type in ("Mel Spectrogram", "Both"):
                    render_mel_spectrogram(ref_processed, title=f"Mel — {ref_label}")
                if viz_type in ("Waveform", "Both"):
                    render_waveform(ref_processed, title=f"Waveform — {ref_label}")

        if probe_processed:
            with spec_right:
                if viz_type in ("Mel Spectrogram", "Both"):
                    render_mel_spectrogram(probe_processed, title="Mel — Probe")
                if viz_type in ("Waveform", "Both"):
                    render_waveform(probe_processed, title="Waveform — Probe")

        # Waveform overlay
        if ref_processed and probe_processed:
            with st.expander("Waveform Overlay"):
                render_waveform_overlay(ref_processed, probe_processed, label_a=ref_label, label_b="Probe")

    # ------------------------------------------------------------------
    # Comparison (verification)
    # ------------------------------------------------------------------
    if ref_bytes and probe_bytes:
        st.divider()

        # We need an enrollment embedding for verification
        enrollment_embedding = None
        if source == "From enrollment cache" and enrollments:
            enrollment_embedding = get_enrollment(ref_label)
        else:
            # Process reference audio to get embedding
            try:
                if ref_processed is None:
                    ref_processed = services.dsp.process(ref_bytes)
                ref_emb = services.encoder.extract_embedding(ref_processed)
                enrollment_embedding = ref_emb.to_list()
            except Exception as exc:
                st.error(f"Failed to extract reference embedding: {exc}")

        if enrollment_embedding and st.button("Compare (Run Verification)"):
            enrollment_json = json.dumps(enrollment_embedding)

            t0 = time.perf_counter()
            try:
                outcome = services.orchestrator.run_verification(
                    raw_bytes=probe_bytes,
                    enrollment_data=enrollment_json,
                )
                latency_ms = (time.perf_counter() - t0) * 1000

                if outcome.overall_passed:
                    st.success(f"Decision: **{outcome.overall_decision}**")
                else:
                    st.error(f"Decision: **{outcome.overall_decision}**")

                render_score_gauge(
                    score=outcome.biometric_score,
                    threshold=outcome.biometric_threshold,
                    raw_score=outcome.biometric_raw_score,
                )

                st.metric("Latency", f"{latency_ms:.0f} ms")

                st.markdown("**Subsystem Results**")
                render_subsystem_table(outcome.subsystem_results)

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
                st.error(f"Comparison failed: {exc}")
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
