"""DSP audio metrics panel component."""

from __future__ import annotations

from typing import TYPE_CHECKING

import librosa
import numpy as np
import pandas as pd
import streamlit as st

if TYPE_CHECKING:
    from vozid.core.dsp import ProcessedAudio


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_audio_metrics(
    processed: ProcessedAudio,
    title: str = "Audio Metrics",
) -> None:
    """Render a metrics panel for a single ``ProcessedAudio`` object.

    Displays duration, speech ratio, estimated SNR, spectral centroid,
    zero-crossing rate, and the SHA-256 hash.
    """
    st.markdown(f"**{title}**")

    snr = _estimate_snr(processed.signal, processed.sample_rate)
    centroid = _compute_spectral_centroid(processed.signal, processed.sample_rate)
    zcr = _compute_zero_crossing_rate(processed.signal)

    cols = st.columns(5)
    cols[0].metric("Duration", f"{processed.duration_sec:.2f}s")
    cols[1].metric("Speech Ratio", f"{processed.speech_ratio:.1%}")
    cols[2].metric("SNR", f"{snr:.1f} dB")
    cols[3].metric("Centroid", f"{centroid:.0f} Hz")
    cols[4].metric("ZCR", f"{zcr:.4f}")

    st.code(f"SHA-256: {processed.sha256_hex}", language="text")


def render_audio_metrics_comparison(
    ref: ProcessedAudio,
    probe: ProcessedAudio,
    ref_label: str = "Reference",
    probe_label: str = "Probe",
) -> None:
    """Render a side-by-side comparison table of DSP metrics for two audios."""
    ref_metrics = _extract_metrics(ref)
    probe_metrics = _extract_metrics(probe)

    rows: list[dict[str, object]] = []
    for key in ref_metrics:
        r_val = ref_metrics[key]
        p_val = probe_metrics[key]
        delta = p_val - r_val if isinstance(r_val, (int, float)) else 0.0
        rows.append(
            {
                "Metric": key,
                ref_label: _format_metric(key, r_val),
                probe_label: _format_metric(key, p_val),
                "Delta": _format_delta(key, delta),
            }
        )

    df = pd.DataFrame(rows)

    def _color_delta(val: str) -> str:
        if val.startswith("+"):
            return "color: #27ae60"
        if val.startswith("-") and val != "-":
            return "color: #e74c3c"
        return ""

    styled = df.style.map(_color_delta, subset=["Delta"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # SHA-256 comparison
    col_l, col_r = st.columns(2)
    with col_l:
        st.code(f"{ref_label} SHA-256: {ref.sha256_hex}", language="text")
    with col_r:
        st.code(f"{probe_label} SHA-256: {probe.sha256_hex}", language="text")


# ---------------------------------------------------------------------------
# Metric extraction helpers
# ---------------------------------------------------------------------------


def _extract_metrics(processed: ProcessedAudio) -> dict[str, float]:
    """Extract all displayable metrics from a ProcessedAudio object."""
    return {
        "Duration (s)": processed.duration_sec,
        "Speech Ratio": processed.speech_ratio,
        "SNR (dB)": _estimate_snr(processed.signal, processed.sample_rate),
        "Spectral Centroid (Hz)": _compute_spectral_centroid(
            processed.signal, processed.sample_rate,
        ),
        "Zero-Crossing Rate": _compute_zero_crossing_rate(processed.signal),
        "RMS Energy": _compute_rms(processed.signal),
    }


def _format_metric(key: str, value: float) -> str:
    if "Ratio" in key or "Rate" in key:
        return f"{value:.4f}"
    if "Duration" in key:
        return f"{value:.2f}"
    if "SNR" in key or "Hz" in key:
        return f"{value:.1f}"
    return f"{value:.6f}"


def _format_delta(key: str, delta: float) -> str:
    if abs(delta) < 1e-8:
        return "-"
    sign = "+" if delta > 0 else ""
    if "Ratio" in key or "Rate" in key:
        return f"{sign}{delta:.4f}"
    if "Duration" in key:
        return f"{sign}{delta:.2f}"
    if "SNR" in key or "Hz" in key:
        return f"{sign}{delta:.1f}"
    return f"{sign}{delta:.6f}"


# ---------------------------------------------------------------------------
# Signal analysis functions
# ---------------------------------------------------------------------------


def _estimate_snr(signal: np.ndarray, sample_rate: int) -> float:
    """Estimate SNR from signal using frame-level energy analysis.

    Uses the bottom 10th percentile of frame energies as the noise floor
    and the top 50th percentile as the signal level.
    """
    frame_length = int(0.025 * sample_rate)  # 25 ms frames
    hop_length = int(0.010 * sample_rate)  # 10 ms hop

    if len(signal) < frame_length:
        return 0.0

    frame_energies: list[float] = []
    for start in range(0, len(signal) - frame_length + 1, hop_length):
        frame = signal[start : start + frame_length]
        energy = float(np.mean(frame**2))
        frame_energies.append(energy)

    if not frame_energies:
        return 0.0

    energies = np.array(frame_energies)
    noise_floor = float(np.percentile(energies, 10))
    signal_level = float(np.percentile(energies, 90))

    if noise_floor <= 0:
        noise_floor = 1e-10

    snr_db = 10 * np.log10(signal_level / noise_floor)
    return float(snr_db)


def _compute_spectral_centroid(signal: np.ndarray, sample_rate: int) -> float:
    """Compute the mean spectral centroid (brightness indicator) in Hz."""
    centroid = librosa.feature.spectral_centroid(y=signal, sr=sample_rate)
    return float(np.mean(centroid))


def _compute_zero_crossing_rate(signal: np.ndarray) -> float:
    """Compute the mean zero-crossing rate of the signal."""
    zcr = librosa.feature.zero_crossing_rate(signal)
    return float(np.mean(zcr))


def _compute_rms(signal: np.ndarray) -> float:
    """Compute the root mean square energy of the signal."""
    return float(np.sqrt(np.mean(signal**2)))
