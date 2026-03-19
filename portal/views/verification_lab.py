"""Verification Lab — comprehensive voice authentication testing dashboard.

Upload or record two audio samples (reference + probe), select the
comparison algorithm, run verification, and visualise detailed metrics
including spectrograms, waveforms, embeddings, and DSP statistics.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np
import streamlit as st

from portal.components.audio_metrics import (
    render_audio_metrics,
    render_audio_metrics_comparison,
)
from portal.components.audio_upload import render_audio_upload
from portal.components.dataset_browser import render_dataset_browser
from portal.components.embedding_viz import (
    render_embedding_comparison,
    render_similarity_breakdown,
)
from portal.components.score_gauge import render_score_gauge
from portal.components.spectrogram import (
    render_mel_spectrogram,
    render_waveform,
    render_waveform_overlay,
)
from portal.components.subsystem_table import render_subsystem_table
from portal.session import (
    append_result,
    get_active_challenge,
    get_enrollment,
    get_enrollment_audio,
    get_lab_embeddings,
    get_lab_processed,
    get_lab_result,
    list_enrollments,
    store_lab_embeddings,
    store_lab_processed,
    store_lab_result,
)

if TYPE_CHECKING:
    from vozid.api.dependencies import ServiceContainer
    from vozid.core.biometrics import VoiceEmbedding
    from vozid.core.dsp import ProcessedAudio


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_COMPARISON_MODES = [
    "Raw Cosine Similarity",
    "Template-Protected Hamming",
    "Full Orchestrated Verification",
]

_INPUT_MODES_REF = ["Upload File", "Record Microphone", "From Enrollment", "From Dataset"]
_INPUT_MODES_PROBE = ["Upload File", "Record Microphone", "From Dataset"]


# ---------------------------------------------------------------------------
# Main render entry point
# ---------------------------------------------------------------------------


def render(services: ServiceContainer) -> None:
    st.header("Verification Lab")
    st.caption(
        "Upload or record two audio samples, select a comparison approach, "
        "and analyse the results with detailed visualisations."
    )

    try:
        # --- Section 1: Audio Input ---
        ref_bytes, ref_label, probe_bytes, probe_label = _render_audio_input(services)

        # --- Section 2: Algorithm Selection ---
        lab_config = _render_algorithm_config(services)

        # --- Section 3: Execution & Results ---
        if ref_bytes and probe_bytes:
            _render_execution(
                services, ref_bytes, ref_label, probe_bytes, probe_label, lab_config,
            )

        # --- Section 4: Visualizations (from cached state) ---
        ref_processed, probe_processed = get_lab_processed()
        ref_emb, probe_emb = get_lab_embeddings()
        lab_result = get_lab_result()

        if ref_processed and probe_processed:
            _render_visualisations(
                ref_processed, probe_processed,
                ref_label or "Reference", probe_label or "Probe",
                ref_emb, probe_emb, lab_result,
            )
    except Exception as exc:
        import traceback

        st.error(f"Verification Lab error: {exc}")
        st.code(traceback.format_exc(), language="text")


# ---------------------------------------------------------------------------
# Section 1: Audio Input
# ---------------------------------------------------------------------------


def _render_audio_input(
    services: ServiceContainer,
) -> tuple[bytes | None, str, bytes | None, str]:
    """Two-column audio input: reference (left) and probe (right)."""
    col_left, col_right = st.columns(2)

    ref_bytes: bytes | None = None
    ref_label = "Reference"
    probe_bytes: bytes | None = None
    probe_label = "Probe"

    # --- Reference audio (left) ---
    with col_left:
        st.subheader("Reference Audio")
        ref_mode = st.radio(
            "Input mode",
            _INPUT_MODES_REF,
            horizontal=True,
            key="lab_ref_mode",
        )

        if ref_mode == "Upload File":
            upload = render_audio_upload("Upload reference audio", key="lab_ref_upload")
            if upload:
                ref_bytes, uploaded = upload
                ref_label = uploaded.name

        elif ref_mode == "Record Microphone":
            recorded = st.audio_input("Record reference audio", key="lab_ref_record")
            if recorded is not None:
                ref_bytes = recorded.getvalue()
                ref_label = "Recorded reference"
                st.audio(ref_bytes)
                st.caption(f"Recorded {len(ref_bytes) / 1024:.1f} KiB")

        elif ref_mode == "From Enrollment":
            enrollments = list_enrollments()
            if enrollments:
                ref_label = st.selectbox(
                    "Select enrollment", enrollments, key="lab_ref_enroll",
                )
                ref_bytes = get_enrollment_audio(ref_label)
                if ref_bytes:
                    st.audio(ref_bytes)
                    st.caption(
                        f"Cached audio for **{ref_label}** "
                        f"({len(ref_bytes) / 1024:.1f} KiB)"
                    )
                else:
                    st.warning("No cached audio for this enrollment.")
            else:
                st.info("No enrollments cached. Enroll a speaker in Test Runner first.")

        elif ref_mode == "From Dataset":
            ds_result = render_dataset_browser(
                label="Select reference audio from dataset",
                key_prefix="lab_ref_ds",
            )
            if ds_result:
                ref_bytes, ref_label = ds_result

    # --- Probe audio (right) ---
    with col_right:
        st.subheader("Probe Audio")
        probe_mode = st.radio(
            "Input mode",
            _INPUT_MODES_PROBE,
            horizontal=True,
            key="lab_probe_mode",
        )

        if probe_mode == "Upload File":
            upload = render_audio_upload("Upload probe audio", key="lab_probe_upload")
            if upload:
                probe_bytes, uploaded = upload
                probe_label = uploaded.name

        elif probe_mode == "Record Microphone":
            recorded = st.audio_input("Record probe audio", key="lab_probe_record")
            if recorded is not None:
                probe_bytes = recorded.getvalue()
                probe_label = "Recorded probe"
                st.audio(probe_bytes)
                st.caption(f"Recorded {len(probe_bytes) / 1024:.1f} KiB")

        elif probe_mode == "From Dataset":
            ds_result = render_dataset_browser(
                label="Select probe audio from dataset",
                key_prefix="lab_probe_ds",
            )
            if ds_result:
                probe_bytes, probe_label = ds_result

    return ref_bytes, ref_label, probe_bytes, probe_label


# ---------------------------------------------------------------------------
# Section 2: Algorithm Configuration
# ---------------------------------------------------------------------------


def _render_algorithm_config(services: ServiceContainer) -> dict[str, Any]:
    """Expander with comparison mode selection and pipeline toggles."""
    config: dict[str, Any] = {
        "mode": _COMPARISON_MODES[0],
        "user_secret": "",
        "liveness_token": None,
    }

    with st.expander("Algorithm Configuration", expanded=False):
        config["mode"] = st.radio(
            "Comparison approach",
            _COMPARISON_MODES,
            key="lab_comparison_mode",
        )

        if config["mode"] == "Template-Protected Hamming":
            if services.template_protector is None:
                st.warning(
                    "Template protection is disabled in the current configuration. "
                    "Set `VOZID_TPL_ENABLED=true` or use profile B/C."
                )
            config["user_secret"] = st.text_input(
                "User secret (required for BioHash)",
                type="password",
                key="lab_user_secret",
            )

        elif config["mode"] == "Full Orchestrated Verification":
            st.info(
                "The orchestrator uses the active profile's settings. "
                "Toggle subsystems via environment variables or profile selection."
            )
            policy = services.policy
            cols = st.columns(4)
            cols[0].checkbox(
                "Anti-Spoof Tier 1", value=policy.tier1_active, disabled=True,
            )
            cols[1].checkbox(
                "Anti-Spoof Tier 2", value=policy.tier2_neural_active, disabled=True,
            )
            cols[2].checkbox(
                "Liveness", value=policy.liveness_required, disabled=True,
            )
            cols[3].checkbox(
                "Template Protection", value=policy.template_protection_enabled, disabled=True,
            )

            # Liveness token integration
            if policy.liveness_required:
                challenge = get_active_challenge()
                if challenge:
                    remaining = challenge["expires_at"] - time.time()
                    if remaining > 0:
                        st.caption(
                            f'Active challenge: "{challenge["display_text"]}" '
                            f"(expires in {remaining:.0f}s)"
                        )
                        config["liveness_token"] = challenge["token"]
                    else:
                        st.warning("Challenge expired. Generate a new one in Test Runner.")
                else:
                    st.warning("Liveness required but no active challenge. Generate one in Test Runner.")

        st.caption(f"Active profile: **{services.policy.profile_name or 'None (defaults)'}**")

    return config


# ---------------------------------------------------------------------------
# Section 3: Execution & Results
# ---------------------------------------------------------------------------


def _render_execution(
    services: ServiceContainer,
    ref_bytes: bytes,
    ref_label: str,
    probe_bytes: bytes,
    probe_label: str,
    lab_config: dict[str, Any],
) -> None:
    """Run button and results display."""
    st.divider()

    if st.button("Run Verification", type="primary", use_container_width=True, key="lab_run"):
        mode = lab_config["mode"]

        with st.spinner("Processing audio and running verification..."):
            t0 = time.perf_counter()
            try:
                if mode == "Raw Cosine Similarity":
                    _execute_cosine(services, ref_bytes, probe_bytes, ref_label, t0)

                elif mode == "Template-Protected Hamming":
                    secret = lab_config.get("user_secret", "")
                    if not secret:
                        st.error("User secret is required for template-protected comparison.")
                        return
                    if services.template_protector is None:
                        st.error("Template protection is not enabled.")
                        return
                    _execute_template_protected(
                        services, ref_bytes, probe_bytes, ref_label, secret, t0,
                    )

                elif mode == "Full Orchestrated Verification":
                    _execute_full_orchestration(
                        services, ref_bytes, probe_bytes, ref_label,
                        lab_config.get("liveness_token"), t0,
                    )

            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000
                st.error(f"Verification failed: {exc}")
                append_result(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "operation": "LAB_VERIFY",
                        "audio_sha256": "",
                        "duration_sec": 0,
                        "speech_ratio": 0,
                        "decision": "ERROR",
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

    # Display cached result if present
    result = get_lab_result()
    if result:
        _display_result(result)


def _execute_cosine(
    services: ServiceContainer,
    ref_bytes: bytes,
    probe_bytes: bytes,
    ref_label: str,
    t0: float,
) -> None:
    """Run raw cosine similarity comparison."""
    ref_processed = services.dsp.process(ref_bytes)
    probe_processed = services.dsp.process(probe_bytes)

    ref_emb = services.encoder.extract_embedding(ref_processed)
    probe_emb = services.encoder.extract_embedding(probe_processed)

    result = services.encoder.verify(ref_emb, probe_emb)
    latency_ms = (time.perf_counter() - t0) * 1000

    # Cache for visualizations
    store_lab_processed(ref=ref_processed, probe=probe_processed)
    store_lab_embeddings(ref=ref_emb, probe=probe_emb)

    lab_result = {
        "mode": "Raw Cosine Similarity",
        "decision": result.decision.value,
        "score": result.score,
        "raw_score": result.raw_score,
        "threshold": result.threshold,
        "latency_ms": latency_ms,
        "ref_sha256": ref_processed.sha256_hex,
        "probe_sha256": probe_processed.sha256_hex,
    }
    store_lab_result(lab_result)

    append_result(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "operation": "LAB_VERIFY",
            "audio_sha256": probe_processed.sha256_hex,
            "duration_sec": probe_processed.duration_sec,
            "speech_ratio": probe_processed.speech_ratio,
            "decision": result.decision.value,
            "biometric_score": result.score,
            "biometric_raw_score": result.raw_score,
            "biometric_threshold": result.threshold,
            "liveness_outcome": None,
            "subsystem_results": [],
            "profile": services.policy.profile_name,
            "error": None,
            "latency_ms": latency_ms,
        }
    )


def _execute_template_protected(
    services: ServiceContainer,
    ref_bytes: bytes,
    probe_bytes: bytes,
    ref_label: str,
    secret: str,
    t0: float,
) -> None:
    """Run template-protected Hamming comparison."""
    ref_processed = services.dsp.process(ref_bytes)
    probe_processed = services.dsp.process(probe_bytes)

    ref_emb = services.encoder.extract_embedding(ref_processed)
    probe_emb = services.encoder.extract_embedding(probe_processed)

    secret_bytes = secret.encode("utf-8")

    # Protect enrollment → generates salt
    ref_template = services.template_protector.protect(ref_emb, secret_bytes)

    # Protect probe → uses same salt for comparable templates
    probe_template = services.template_protector.protect(
        probe_emb, secret_bytes, salt=ref_template.salt,
    )

    tp_result = services.template_protector.verify_protected(ref_template, probe_template)
    latency_ms = (time.perf_counter() - t0) * 1000

    store_lab_processed(ref=ref_processed, probe=probe_processed)
    store_lab_embeddings(ref=ref_emb, probe=probe_emb)

    lab_result = {
        "mode": "Template-Protected Hamming",
        "decision": tp_result.decision.value,
        "score": tp_result.score,
        "raw_score": None,
        "threshold": tp_result.threshold,
        "hamming_distance": tp_result.hamming_distance,
        "projection_dim": ref_template.projection_dim,
        "latency_ms": latency_ms,
        "ref_sha256": ref_processed.sha256_hex,
        "probe_sha256": probe_processed.sha256_hex,
    }
    store_lab_result(lab_result)

    append_result(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "operation": "LAB_VERIFY",
            "audio_sha256": probe_processed.sha256_hex,
            "duration_sec": probe_processed.duration_sec,
            "speech_ratio": probe_processed.speech_ratio,
            "decision": tp_result.decision.value,
            "biometric_score": tp_result.score,
            "biometric_raw_score": None,
            "biometric_threshold": tp_result.threshold,
            "liveness_outcome": None,
            "subsystem_results": [],
            "profile": services.policy.profile_name,
            "error": None,
            "latency_ms": latency_ms,
        }
    )


def _execute_full_orchestration(
    services: ServiceContainer,
    ref_bytes: bytes,
    probe_bytes: bytes,
    ref_label: str,
    liveness_token: str | None,
    t0: float,
) -> None:
    """Run the full orchestrated verification pipeline."""
    # Process reference for visualization (orchestrator only processes probe)
    ref_processed = services.dsp.process(ref_bytes)
    ref_emb = services.encoder.extract_embedding(ref_processed)

    # Get enrollment embedding
    enrollments = list_enrollments()
    enrollment_embedding = get_enrollment(ref_label) if ref_label in enrollments else None

    if enrollment_embedding is None:
        enrollment_embedding = ref_emb.to_list()

    enrollment_json = json.dumps(enrollment_embedding)

    outcome = services.orchestrator.run_verification(
        raw_bytes=probe_bytes,
        enrollment_data=enrollment_json,
        liveness_token=liveness_token,
    )
    latency_ms = (time.perf_counter() - t0) * 1000

    # Process probe for visualization
    probe_processed = services.dsp.process(probe_bytes)
    probe_emb = services.encoder.extract_embedding(probe_processed)

    store_lab_processed(ref=ref_processed, probe=probe_processed)
    store_lab_embeddings(ref=ref_emb, probe=probe_emb)

    lab_result = {
        "mode": "Full Orchestrated Verification",
        "decision": outcome.overall_decision,
        "score": outcome.biometric_score,
        "raw_score": outcome.biometric_raw_score,
        "threshold": outcome.biometric_threshold,
        "latency_ms": latency_ms,
        "liveness_outcome": outcome.liveness_outcome,
        "subsystem_results": outcome.subsystem_results,
        "receipt": outcome.receipt,
        "ref_sha256": ref_processed.sha256_hex,
        "probe_sha256": outcome.audio_sha256,
    }
    store_lab_result(lab_result)

    append_result(
        {
            "timestamp": outcome.timestamp,
            "operation": "LAB_VERIFY",
            "audio_sha256": outcome.audio_sha256,
            "duration_sec": probe_processed.duration_sec,
            "speech_ratio": probe_processed.speech_ratio,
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


# ---------------------------------------------------------------------------
# Result display
# ---------------------------------------------------------------------------


def _display_result(result: dict[str, Any]) -> None:
    """Render the cached lab result."""
    st.divider()
    st.subheader("Results")

    # Decision banner
    decision = result.get("decision", "UNKNOWN")
    if decision == "ACCEPT":
        st.success(f"Decision: **{decision}**")
    elif decision == "REJECT":
        st.error(f"Decision: **{decision}**")
    else:
        st.warning(f"Decision: **{decision}**")

    # Score gauge
    score = result.get("score")
    raw_score = result.get("raw_score")
    threshold = result.get("threshold")
    if score is not None and threshold is not None:
        render_score_gauge(score, threshold, raw_score)

    # Mode-specific details
    mode = result.get("mode", "")
    cols = st.columns(3)
    cols[0].metric("Latency", f"{result.get('latency_ms', 0):.0f} ms")
    cols[1].metric("Mode", mode.split()[0])

    if mode == "Template-Protected Hamming":
        cols[2].metric(
            "Hamming Distance",
            f"{result.get('hamming_distance', '-')} / {result.get('projection_dim', '-')}",
        )
    elif mode == "Full Orchestrated Verification":
        liveness = result.get("liveness_outcome")
        cols[2].metric("Liveness", liveness or "N/A")

    # Subsystem table (full orchestration only)
    subsystem_results = result.get("subsystem_results")
    if subsystem_results and not isinstance(subsystem_results, list):
        st.markdown("**Subsystem Results**")
        render_subsystem_table(subsystem_results)
    elif isinstance(subsystem_results, list) and subsystem_results:
        # Already dict-serialised from append_result
        pass

    # Audit receipt (full orchestration only)
    receipt = result.get("receipt")
    if receipt is not None:
        with st.expander("Audit Receipt"):
            try:
                st.json(json.loads(receipt.to_json()))
            except (AttributeError, TypeError):
                st.json(receipt if isinstance(receipt, dict) else str(receipt))

    # Similarity breakdown visualization
    if score is not None and raw_score is not None and threshold is not None:
        render_similarity_breakdown(score, raw_score, threshold)


# ---------------------------------------------------------------------------
# Section 4: Visualizations
# ---------------------------------------------------------------------------


def _render_visualisations(
    ref_processed: ProcessedAudio,
    probe_processed: ProcessedAudio,
    ref_label: str,
    probe_label: str,
    ref_emb: VoiceEmbedding | None,
    probe_emb: VoiceEmbedding | None,
    lab_result: dict[str, Any] | None,
) -> None:
    """Tabbed visualization section."""
    st.divider()
    st.subheader("Audio Analysis")

    tabs = st.tabs(["Spectrograms", "Audio Metrics", "Embeddings", "Waveform Overlay"])

    # --- Spectrograms tab ---
    with tabs[0]:
        col_l, col_r = st.columns(2)
        with col_l:
            render_mel_spectrogram(ref_processed, title=f"Mel — {ref_label}")
            render_waveform(ref_processed, title=f"Waveform — {ref_label}")
        with col_r:
            render_mel_spectrogram(probe_processed, title=f"Mel — {probe_label}")
            render_waveform(probe_processed, title=f"Waveform — {probe_label}")

    # --- Audio Metrics tab ---
    with tabs[1]:
        render_audio_metrics_comparison(
            ref_processed, probe_processed,
            ref_label=ref_label, probe_label=probe_label,
        )
        st.divider()
        col_l, col_r = st.columns(2)
        with col_l:
            render_audio_metrics(ref_processed, title=f"Detail — {ref_label}")
        with col_r:
            render_audio_metrics(probe_processed, title=f"Detail — {probe_label}")

    # --- Embeddings tab ---
    with tabs[2]:
        if ref_emb is not None and probe_emb is not None:
            render_embedding_comparison(
                ref_emb, probe_emb,
                ref_label=ref_label, probe_label=probe_label,
            )

            # Show similarity breakdown if we have scores
            if lab_result:
                score = lab_result.get("score")
                raw_score = lab_result.get("raw_score")
                threshold = lab_result.get("threshold")
                if score is not None and raw_score is not None and threshold is not None:
                    st.divider()
                    render_similarity_breakdown(score, raw_score, threshold)
        else:
            st.info("Run a comparison to generate embeddings for visualisation.")

    # --- Waveform Overlay tab ---
    with tabs[3]:
        render_waveform_overlay(
            ref_processed, probe_processed,
            label_a=ref_label, label_b=probe_label,
        )
