"""Shared test fixtures for the VozID test suite."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from config.settings import (
    AudioSettings,
    BiometricsSettings,
    LivenessSettings,
    SecuritySettings,
)


# ---------------------------------------------------------------------------
# Utility — synthetic audio generation
# ---------------------------------------------------------------------------


def make_wav_bytes(
    *,
    duration_sec: float = 2.0,
    sample_rate: int = 16_000,
    frequency: float = 440.0,
    amplitude: float = 0.5,
    channels: int = 1,
) -> bytes:
    """Generate a synthetic WAV file as bytes.

    Creates a sine-wave tone encoded as 16-bit PCM WAV.  A small amount
    of Gaussian noise is mixed in to improve WebRTC VAD speech detection
    (pure tones can fool the classifier).
    """
    n_samples = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)
    signal = amplitude * np.sin(2 * np.pi * frequency * t)
    # Add light noise so VAD sees broadband energy (more speech-like)
    rng = np.random.default_rng(42)
    signal = signal + 0.02 * rng.standard_normal(n_samples)
    signal = signal.astype(np.float32)

    if channels > 1:
        signal = np.column_stack([signal] * channels)

    buf = io.BytesIO()
    sf.write(buf, signal, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Settings fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def audio_settings() -> AudioSettings:
    """Default audio settings for tests."""
    return AudioSettings()


@pytest.fixture()
def biometrics_settings() -> BiometricsSettings:
    """Default biometrics settings for tests."""
    return BiometricsSettings()


@pytest.fixture()
def liveness_settings() -> LivenessSettings:
    """Liveness settings with a stable test HMAC secret."""
    return LivenessSettings(hmac_secret="test-secret-key-for-unit-tests")


@pytest.fixture()
def security_settings() -> SecuritySettings:
    """Default security settings (unsigned mode)."""
    return SecuritySettings()


# ---------------------------------------------------------------------------
# Audio fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def wav_bytes_mono() -> bytes:
    """2-second mono WAV at 16 kHz."""
    return make_wav_bytes()


@pytest.fixture()
def wav_bytes_stereo() -> bytes:
    """2-second stereo WAV at 16 kHz."""
    return make_wav_bytes(channels=2)
