"""Integration test fixtures — real services, mocked ML models only.

Every fixture here wires up *real* domain objects (AudioProcessor,
IntegrityManager, etc.) so we exercise actual cross-module data flow.
Only the heavy neural-network models (ECAPA-TDNN and Whisper) are
replaced with lightweight fakes that return deterministic outputs.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from config.settings import (
    AudioSettings,
    BiometricsSettings,
    LivenessSettings,
    SecuritySettings,
)
from tests.conftest import make_wav_bytes
from vozid.core.biometrics import SpeakerEncoder
from vozid.core.dsp import AudioProcessor
from vozid.core.liveness import LivenessVerifier
from vozid.core.security import IntegrityManager


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@pytest.fixture()
def audio_settings() -> AudioSettings:
    return AudioSettings()


@pytest.fixture()
def biometrics_settings() -> BiometricsSettings:
    return BiometricsSettings(embedding_dim=192)


@pytest.fixture()
def liveness_settings() -> LivenessSettings:
    return LivenessSettings(
        hmac_secret="integration-test-secret-key",
        challenge_type="DIGIT_SEQUENCE",
        digit_count=5,
        challenge_ttl_sec=60,
        min_match_ratio=0.85,
    )


@pytest.fixture()
def security_settings() -> SecuritySettings:
    return SecuritySettings(signing_algorithm="ECDSA_P256")


# ---------------------------------------------------------------------------
# Real AudioProcessor (with VAD mocked for synthetic audio reliability)
# ---------------------------------------------------------------------------


@pytest.fixture()
def audio_processor(audio_settings: AudioSettings) -> AudioProcessor:
    """Real AudioProcessor.

    VAD is patched so synthetic sine-wave audio passes reliably — the
    alternative is loading real speech recordings which adds heavyweight
    test fixtures.  All other DSP stages (load, normalise, pre-emphasis,
    mel extraction, SHA-256 hash) run as they would in production.
    """
    processor = AudioProcessor(audio_settings)

    original_apply_vad = processor._apply_vad

    def _deterministic_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the full signal as speech with 90% ratio."""
        return signal, 0.9

    processor._apply_vad = _deterministic_vad  # type: ignore[assignment]
    return processor


# ---------------------------------------------------------------------------
# SpeakerEncoder with a fake ECAPA-TDNN model
# ---------------------------------------------------------------------------


class _FakeEcapaTdnn:
    """Deterministic fake that produces stable 192-dim embeddings.

    The embedding is derived from the waveform's mean and energy so that
    different audio inputs produce different (but reproducible) vectors.
    This lets integration tests exercise the full extract→score→verify
    pipeline with meaningful similarity behaviour.
    """

    def encode_batch(self, wavs: torch.Tensor, **kwargs: object) -> torch.Tensor:
        rng = np.random.default_rng(
            seed=int(abs(wavs.sum().item()) * 1e6) % (2**31),
        )
        vec = rng.standard_normal(192).astype(np.float32)
        return torch.from_numpy(vec).unsqueeze(0).unsqueeze(0)  # (1, 1, 192)


@pytest.fixture()
def speaker_encoder(biometrics_settings: BiometricsSettings) -> SpeakerEncoder:
    """Real SpeakerEncoder with a fake ECAPA-TDNN model injected."""
    encoder = SpeakerEncoder(biometrics_settings)
    encoder._model = _FakeEcapaTdnn()  # type: ignore[assignment]
    return encoder


# ---------------------------------------------------------------------------
# LivenessVerifier with a fake Whisper model
# ---------------------------------------------------------------------------


class _FakeWhisper:
    """Fake Whisper model whose transcription output is configurable.

    By default returns the *exact challenge text* so the liveness check
    passes.  Tests can override ``next_transcription`` to simulate
    mismatches or Whisper hallucinations.
    """

    def __init__(self) -> None:
        self.next_transcription: str = ""
        self.next_language: str = "en"

    def transcribe(
        self,
        audio: np.ndarray,
        **kwargs: object,
    ) -> dict[str, object]:
        return {"text": self.next_transcription, "language": self.next_language}


@pytest.fixture()
def fake_whisper() -> _FakeWhisper:
    """Expose the fake Whisper model for per-test configuration."""
    return _FakeWhisper()


@pytest.fixture()
def liveness_verifier(
    liveness_settings: LivenessSettings,
    fake_whisper: _FakeWhisper,
) -> LivenessVerifier:
    """Real LivenessVerifier with a fake Whisper model injected."""
    verifier = LivenessVerifier(liveness_settings)
    verifier._model = fake_whisper  # type: ignore[assignment]
    return verifier


# ---------------------------------------------------------------------------
# IntegrityManager with real ECDSA key pair
# ---------------------------------------------------------------------------


@pytest.fixture()
def integrity_manager(security_settings: SecuritySettings) -> IntegrityManager:
    """Real IntegrityManager with a freshly-generated ECDSA key pair."""
    mgr = IntegrityManager(security_settings)
    private_pem, public_pem = mgr.generate_key_pair()
    mgr.load_private_key(private_pem)
    mgr.load_public_key(public_pem)
    return mgr


# ---------------------------------------------------------------------------
# Audio fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def enrollment_wav() -> bytes:
    """Synthetic WAV for enrollment (440 Hz tone, 2 s)."""
    return make_wav_bytes(frequency=440.0, duration_sec=2.0)


@pytest.fixture()
def probe_wav_same_speaker() -> bytes:
    """Synthetic WAV from the *same* speaker (440 Hz, 2 s, same seed)."""
    return make_wav_bytes(frequency=440.0, duration_sec=2.0)


@pytest.fixture()
def probe_wav_different_speaker() -> bytes:
    """Synthetic WAV from a *different* speaker (880 Hz, 2 s).

    The different frequency produces a different waveform → different
    embedding from the fake model → lower similarity score.
    """
    return make_wav_bytes(frequency=880.0, duration_sec=2.0)
