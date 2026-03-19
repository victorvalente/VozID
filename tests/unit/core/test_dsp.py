"""Unit tests for vozid.core.dsp — AudioProcessor."""

from __future__ import annotations

import hashlib
import struct
from unittest.mock import patch

import numpy as np
import pytest

from config.settings import AudioSettings
from tests.conftest import make_wav_bytes
from vozid.common.exceptions import (
    AudioFormatError,
    AudioLoadError,
    AudioTooShortError,
    VADError,
)
from vozid.core.dsp import AudioProcessor, ProcessedAudio


# ---------------------------------------------------------------------------
# SHA-256 hashing
# ---------------------------------------------------------------------------


class TestHashRaw:
    """Tests for SHA-256 hashing of raw input bytes."""

    def test_known_hash(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        data = b"hello vozid"
        expected = hashlib.sha256(data).hexdigest()
        assert processor._hash_raw(data) == expected

    def test_empty_bytes(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        expected = hashlib.sha256(b"").hexdigest()
        assert processor._hash_raw(b"") == expected

    def test_deterministic(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        data = b"same input"
        assert processor._hash_raw(data) == processor._hash_raw(data)


# ---------------------------------------------------------------------------
# Size and duration limits
# ---------------------------------------------------------------------------


class TestSizeLimit:
    """Tests for upload size enforcement."""

    def test_within_limit_passes(self) -> None:
        settings = AudioSettings(max_audio_bytes=1024)
        processor = AudioProcessor(settings)
        processor._enforce_size_limit(b"x" * 1024)  # Should not raise

    def test_exceeding_limit_raises(self) -> None:
        settings = AudioSettings(max_audio_bytes=100)
        processor = AudioProcessor(settings)
        with pytest.raises(AudioFormatError, match="exceeds"):
            processor._enforce_size_limit(b"x" * 101)


class TestMaxDuration:
    """Tests for audio duration enforcement."""

    def test_within_limit_passes(self) -> None:
        settings = AudioSettings(max_audio_duration_sec=5.0)
        processor = AudioProcessor(settings)
        signal = np.zeros(32_000, dtype=np.float32)  # 2s at 16 kHz
        processor._enforce_max_duration(signal)  # Should not raise

    def test_exceeding_limit_raises(self) -> None:
        settings = AudioSettings(max_audio_duration_sec=1.0)
        processor = AudioProcessor(settings)
        signal = np.zeros(32_000, dtype=np.float32)  # 2s at 16 kHz
        with pytest.raises(AudioFormatError, match="exceeds"):
            processor._enforce_max_duration(signal)


# ---------------------------------------------------------------------------
# Normalisation (mono downmix + resampling)
# ---------------------------------------------------------------------------


class TestNormalise:
    """Tests for mono downmix and resampling."""

    def test_mono_passthrough(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        signal = np.random.default_rng(0).standard_normal(16_000).astype(np.float32)
        result = processor.normalise(signal, 16_000)
        assert result.ndim == 1
        assert result.dtype == np.float32
        assert len(result) == 16_000

    def test_resampling(self) -> None:
        settings = AudioSettings(target_sample_rate=16_000)
        processor = AudioProcessor(settings)
        signal = np.random.default_rng(0).standard_normal(8_000).astype(np.float32)
        result = processor.normalise(signal, 8_000)
        # Resampled from 8 kHz → 16 kHz: ~16 000 samples
        assert abs(len(result) - 16_000) < 100
        assert result.dtype == np.float32

    def test_no_resampling_when_same_rate(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        signal = np.random.default_rng(0).standard_normal(16_000).astype(np.float32)
        result = processor.normalise(signal, 16_000)
        assert len(result) == 16_000

    def test_output_is_contiguous(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        signal = np.random.default_rng(0).standard_normal(8_000).astype(np.float32)
        result = processor.normalise(signal, 8_000)
        assert result.flags["C_CONTIGUOUS"]


# ---------------------------------------------------------------------------
# Pre-emphasis filter
# ---------------------------------------------------------------------------


class TestPreEmphasis:
    """Tests for the first-order high-pass filter."""

    def test_disabled_when_coeff_zero(self) -> None:
        settings = AudioSettings(pre_emphasis_coeff=0.0)
        processor = AudioProcessor(settings)
        signal = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = processor._pre_emphasis(signal)
        np.testing.assert_array_equal(result, signal)

    def test_first_sample_preserved(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        signal = np.array([0.5, 0.3, 0.1], dtype=np.float32)
        result = processor._pre_emphasis(signal)
        assert result[0] == signal[0]

    def test_known_values(self) -> None:
        settings = AudioSettings(pre_emphasis_coeff=0.97)
        processor = AudioProcessor(settings)
        signal = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        result = processor._pre_emphasis(signal)
        # y[0] = 1.0, y[1] = 1 - 0.97*1 = 0.03, y[2] = 1 - 0.97*1 = 0.03
        expected = np.array([1.0, 0.03, 0.03], dtype=np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_output_same_length(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        signal = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
        result = processor._pre_emphasis(signal)
        assert len(result) == len(signal)


# ---------------------------------------------------------------------------
# Float-to-PCM16 conversion
# ---------------------------------------------------------------------------


class TestFloatToPcm16:
    """Tests for float32 → 16-bit PCM conversion."""

    def test_zero_signal(self) -> None:
        signal = np.zeros(10, dtype=np.float32)
        result = AudioProcessor._float_to_pcm16(signal)
        assert len(result) == 20  # 10 samples × 2 bytes

    def test_clipping(self) -> None:
        signal = np.array([2.0, -2.0], dtype=np.float32)
        result = AudioProcessor._float_to_pcm16(signal)
        values = struct.unpack("<2h", result)
        assert values[0] == 32767
        assert values[1] == -32767

    def test_byte_length(self) -> None:
        signal = np.random.default_rng(0).standard_normal(500).astype(np.float32)
        result = AudioProcessor._float_to_pcm16(signal)
        assert len(result) == 1000


# ---------------------------------------------------------------------------
# Mel-spectrogram extraction
# ---------------------------------------------------------------------------


class TestExtractMel:
    """Tests for Mel-Filterbank extraction."""

    def test_shape_and_dtype(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        signal = np.random.default_rng(0).standard_normal(16_000).astype(np.float32)
        mel = processor.extract_mel(signal)
        assert mel.shape[0] == audio_settings.n_mels  # 80
        assert mel.ndim == 2
        assert mel.dtype == np.float32

    def test_longer_signal_more_frames(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        short = np.random.default_rng(0).standard_normal(8_000).astype(np.float32)
        long = np.random.default_rng(1).standard_normal(16_000).astype(np.float32)
        mel_short = processor.extract_mel(short)
        mel_long = processor.extract_mel(long)
        assert mel_long.shape[1] > mel_short.shape[1]


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------


class TestLoadAudio:
    """Tests for decoding audio bytes."""

    def test_valid_wav(
        self, audio_settings: AudioSettings, wav_bytes_mono: bytes,
    ) -> None:
        processor = AudioProcessor(audio_settings)
        signal, sr = processor.load_audio_from_bytes(wav_bytes_mono)
        assert isinstance(signal, np.ndarray)
        assert signal.dtype == np.float32
        assert sr == 16_000

    def test_invalid_bytes_raises(self, audio_settings: AudioSettings) -> None:
        processor = AudioProcessor(audio_settings)
        with pytest.raises(AudioLoadError, match="Unable to decode"):
            processor.load_audio_from_bytes(b"not audio data at all")

    def test_oversized_input_rejected(self) -> None:
        settings = AudioSettings(max_audio_bytes=100)
        processor = AudioProcessor(settings)
        wav = make_wav_bytes()
        with pytest.raises(AudioFormatError, match="exceeds"):
            processor.load_audio_from_bytes(wav)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


class TestProcess:
    """Tests for the full DSP pipeline (with mocked VAD for reliability)."""

    def test_returns_processed_audio(
        self, audio_settings: AudioSettings, wav_bytes_mono: bytes,
    ) -> None:
        processor = AudioProcessor(audio_settings)

        # Mock VAD to return the signal unchanged with 80% speech ratio,
        # avoiding flakiness from WebRTC VAD on synthetic audio.
        original_vad = processor._apply_vad

        def mock_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
            return signal, 0.8

        with patch.object(processor, "_apply_vad", side_effect=mock_vad):
            result = processor.process(wav_bytes_mono)

        assert isinstance(result, ProcessedAudio)
        assert result.sample_rate == 16_000
        assert result.signal.dtype == np.float32
        assert result.mel_spectrogram.ndim == 2
        assert result.speech_ratio == 0.8
        assert result.duration_sec > 0
        assert len(result.sha256_hex) == 64

    def test_sha256_matches_raw_input(
        self, audio_settings: AudioSettings, wav_bytes_mono: bytes,
    ) -> None:
        processor = AudioProcessor(audio_settings)

        def mock_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
            return signal, 1.0

        with patch.object(processor, "_apply_vad", side_effect=mock_vad):
            result = processor.process(wav_bytes_mono)

        expected = hashlib.sha256(wav_bytes_mono).hexdigest()
        assert result.sha256_hex == expected

    def test_oversized_input_raises(self) -> None:
        settings = AudioSettings(max_audio_bytes=100)
        processor = AudioProcessor(settings)
        wav = make_wav_bytes()
        with pytest.raises(AudioFormatError, match="exceeds"):
            processor.process(wav)

    def test_too_long_input_raises(self) -> None:
        settings = AudioSettings(max_audio_duration_sec=0.5)
        processor = AudioProcessor(settings)
        wav = make_wav_bytes(duration_sec=2.0)
        with pytest.raises(AudioFormatError, match="exceeds"):
            processor.process(wav)

    def test_too_short_speech_raises(self) -> None:
        settings = AudioSettings(min_speech_duration_sec=5.0)
        processor = AudioProcessor(settings)
        wav = make_wav_bytes(duration_sec=2.0)

        def mock_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
            return signal, 1.0

        with patch.object(processor, "_apply_vad", side_effect=mock_vad):
            with pytest.raises(AudioTooShortError, match="below"):
                processor.process(wav)

    def test_processed_audio_is_frozen(
        self, audio_settings: AudioSettings, wav_bytes_mono: bytes,
    ) -> None:
        processor = AudioProcessor(audio_settings)

        def mock_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
            return signal, 0.9

        with patch.object(processor, "_apply_vad", side_effect=mock_vad):
            result = processor.process(wav_bytes_mono)

        with pytest.raises(AttributeError):
            result.sample_rate = 8000  # type: ignore[misc]


# ---------------------------------------------------------------------------
# VAD settings validation
# ---------------------------------------------------------------------------


class TestVadSettings:
    """Tests for VAD configuration constraints."""

    def test_valid_frame_durations(self) -> None:
        for ms in (10, 20, 30):
            AudioProcessor(AudioSettings(vad_frame_duration_ms=ms))

    def test_invalid_frame_duration_raises(self) -> None:
        with pytest.raises(ValueError, match="vad_frame_duration_ms"):
            AudioProcessor(AudioSettings(vad_frame_duration_ms=15))


# ---------------------------------------------------------------------------
# Guard tests — verify transformations actually modify data
# ---------------------------------------------------------------------------


class TestTransformationGuards:
    """Tests that would fail if a pipeline stage silently became a no-op.

    These are "assertion-dense" tests that check concrete values, not just
    types or shapes.  They exist specifically to catch bugs where a step
    is accidentally bypassed or returns unchanged data.
    """

    def test_pre_emphasis_actually_modifies_signal(
        self, audio_settings: AudioSettings,
    ) -> None:
        """If pre-emphasis were a no-op, this test would catch it."""
        processor = AudioProcessor(audio_settings)  # default coeff=0.97
        signal = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        result = processor._pre_emphasis(signal)
        assert not np.array_equal(signal, result), "Pre-emphasis did not modify signal"
        # y[1] = 1.0 - 0.97*1.0 = 0.03 — verify the exact value
        assert result[1] == pytest.approx(0.03, abs=1e-5)

    def test_mel_spectrogram_has_nonzero_energy(
        self, audio_settings: AudioSettings,
    ) -> None:
        """If mel extraction returned zeros, this catches it."""
        processor = AudioProcessor(audio_settings)
        signal = np.random.default_rng(42).standard_normal(16_000).astype(np.float32)
        mel = processor.extract_mel(signal)
        assert np.abs(mel).sum() > 0, "Mel spectrogram is all zeros"
        # Max should be well above the log floor log(1e-10) ≈ -23
        assert mel.max() > -20, "Mel values suspiciously close to log floor"

    def test_stereo_downmix_produces_mono(
        self, audio_settings: AudioSettings, wav_bytes_stereo: bytes,
    ) -> None:
        """Verify stereo input is actually downmixed to 1-D mono."""
        processor = AudioProcessor(audio_settings)
        signal, sr = processor.load_audio_from_bytes(wav_bytes_stereo)
        mono = processor.normalise(signal, sr)
        assert mono.ndim == 1, f"Expected 1-D mono, got ndim={mono.ndim}"

    def test_pcm16_known_value_roundtrip(self) -> None:
        """Verify specific float32 → PCM16 conversions are numerically correct."""
        signal = np.array([0.5, -0.5, 0.0, 1.0, -1.0], dtype=np.float32)
        pcm = AudioProcessor._float_to_pcm16(signal)
        values = struct.unpack(f"<{len(signal)}h", pcm)
        # 0.5 * 32767 = 16383.5 → truncated to 16383
        assert values[0] == 16383
        assert values[1] == -16383
        assert values[2] == 0
        assert values[3] == 32767   # +1.0 clips to max
        assert values[4] == -32767  # -1.0 clips to min

    def test_sha256_is_of_raw_bytes_not_processed_signal(
        self, audio_settings: AudioSettings, wav_bytes_mono: bytes,
    ) -> None:
        """Critical invariant: hash anchors to the original upload, not the
        processed waveform.  If the hash was accidentally computed post-DSP,
        this test would catch the bug."""
        processor = AudioProcessor(audio_settings)

        def mock_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
            return signal, 0.9

        with patch.object(processor, "_apply_vad", side_effect=mock_vad):
            result = processor.process(wav_bytes_mono)

        # Must match raw bytes
        expected = hashlib.sha256(wav_bytes_mono).hexdigest()
        assert result.sha256_hex == expected

        # Must NOT match the processed signal's bytes (different representation)
        signal_hash = hashlib.sha256(result.signal.tobytes()).hexdigest()
        assert result.sha256_hex != signal_hash, (
            "Hash equals processed signal hash — hash may be computed post-DSP"
        )

    def test_full_pipeline_produces_consistent_output(
        self, audio_settings: AudioSettings, wav_bytes_mono: bytes,
    ) -> None:
        """Determinism guard: same input + config must produce identical output."""
        processor = AudioProcessor(audio_settings)

        def mock_vad(signal: np.ndarray) -> tuple[np.ndarray, float]:
            return signal, 0.9

        with patch.object(processor, "_apply_vad", side_effect=mock_vad):
            r1 = processor.process(wav_bytes_mono)

        with patch.object(processor, "_apply_vad", side_effect=mock_vad):
            r2 = processor.process(wav_bytes_mono)

        assert r1.sha256_hex == r2.sha256_hex
        np.testing.assert_array_equal(r1.signal, r2.signal)
        np.testing.assert_array_equal(r1.mel_spectrogram, r2.mel_spectrogram)
