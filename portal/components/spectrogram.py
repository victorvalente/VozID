"""Mel spectrogram and waveform visualisation via matplotlib."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

if TYPE_CHECKING:
    from vozid.core.dsp import ProcessedAudio


def render_mel_spectrogram(
    processed: ProcessedAudio,
    title: str = "Mel Spectrogram",
) -> None:
    """Display the mel spectrogram from a ``ProcessedAudio`` object."""
    fig, ax = plt.subplots(figsize=(10, 3))
    mel = processed.mel_spectrogram
    img = ax.imshow(
        mel,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="magma",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mel bin")
    fig.colorbar(img, ax=ax, format="%.1f")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_waveform(
    processed: ProcessedAudio,
    title: str = "Waveform",
) -> None:
    """Display the time-domain waveform from a ``ProcessedAudio`` object."""
    fig, ax = plt.subplots(figsize=(10, 2))
    signal = processed.signal
    time_axis = np.linspace(0, processed.duration_sec, num=len(signal))
    ax.plot(time_axis, signal, linewidth=0.4, color="#2980b9")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, processed.duration_sec)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_waveform_overlay(
    processed_a: ProcessedAudio,
    processed_b: ProcessedAudio,
    label_a: str = "Enrollment",
    label_b: str = "Probe",
) -> None:
    """Overlay two waveforms on the same axes for visual comparison."""
    fig, ax = plt.subplots(figsize=(10, 3))

    sig_a = processed_a.signal
    sig_b = processed_b.signal
    t_a = np.linspace(0, processed_a.duration_sec, num=len(sig_a))
    t_b = np.linspace(0, processed_b.duration_sec, num=len(sig_b))

    ax.plot(t_a, sig_a, linewidth=0.4, color="#2980b9", alpha=0.7, label=label_a)
    ax.plot(t_b, sig_b, linewidth=0.4, color="#e74c3c", alpha=0.7, label=label_b)
    ax.set_title("Waveform Overlay", fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
