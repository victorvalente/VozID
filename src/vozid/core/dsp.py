"""Digital Signal Processing pipeline for VozID.

This module is the entry-point for all raw-audio transformations. It converts
untrusted byte payloads into ML-ready Mel-Filterbank tensors while enforcing
strict duration, format, and speech-presence constraints.

Design principles
-----------------
* **In-memory only** — no intermediate files are written to disk (LGPD/GDPR).
* **Fail-fast** — every public method validates preconditions and raises
  domain-specific exceptions so callers never receive silently degraded data.
* **Deterministic** — given the same bytes + config the output is bit-identical,
  which is essential for the forensic chain-of-custody hash.

Typical usage::

    from vozid.core.dsp import AudioProcessor
    from config.settings import AudioSettings

    processor = AudioProcessor(AudioSettings())
    result = processor.process(raw_bytes)
    mel_features = result.mel_spectrogram   # numpy array ready for the model
    audio_hash  = result.sha256_hex         # integrity fingerprint
"""

from __future__ import annotations

import hashlib
import io
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import librosa
import numpy as np
import soundfile as sf
import webrtcvad

if TYPE_CHECKING:
    from config.settings import AudioSettings

from vozid.common.exceptions import (
    AudioFormatError,
    AudioLoadError,
    AudioTooShortError,
    VADError,
)
from vozid.common.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Public data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProcessedAudio:
    """Immutable result of the full DSP pipeline.

    Attributes:
        signal: Normalised mono float32 waveform at the target sample rate.
        sample_rate: The sample rate of ``signal`` (always equals config target).
        mel_spectrogram: Mel-Filterbank feature matrix shaped
            ``(n_mels, time_frames)``, float32, ready for model ingestion.
        speech_ratio: Fraction of original audio classified as speech by VAD
            (0.0–1.0).  Useful for quality scoring.
        duration_sec: Effective duration in seconds *after* silence removal.
        sha256_hex: SHA-256 hex digest of the **raw input bytes** (pre-processing),
            anchoring the chain-of-custody to the original upload.
    """

    signal: np.ndarray
    sample_rate: int
    mel_spectrogram: np.ndarray
    speech_ratio: float
    duration_sec: float
    sha256_hex: str
    _metadata: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core processor
# ---------------------------------------------------------------------------


class AudioProcessor:
    """Stateless, thread-safe audio processing pipeline.

    Each instance is bound to an immutable ``AudioSettings`` snapshot so that
    concurrent requests never race on configuration values.

    Args:
        settings: Frozen DSP configuration (sample rate, VAD aggression, etc.).
    """

    # Supported frame durations for WebRTC VAD (milliseconds).
    _VALID_VAD_FRAME_MS = frozenset({10, 20, 30})

    def __init__(self, settings: AudioSettings) -> None:
        self._cfg = settings
        self._vad = self._build_vad(settings.vad_aggressiveness)
        self._validate_settings()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, raw_bytes: bytes) -> ProcessedAudio:
        """Run the full pipeline: decode → normalise → VAD → features.

        This is the **only** method most callers need. It orchestrates every
        transformation step and returns a single immutable result object.

        Args:
            raw_bytes: Raw audio file content (WAV, FLAC, OGG, MP3, etc.).
                Must not exceed ``settings.max_audio_bytes``.

        Returns:
            A ``ProcessedAudio`` snapshot containing the cleaned waveform,
            Mel features, and an integrity hash of the original bytes.

        Raises:
            AudioLoadError: ``raw_bytes`` cannot be decoded.
            AudioFormatError: Container / codec is not supported.
            AudioTooShortError: Effective speech duration is below threshold.
            VADError: No speech frames detected at all.
        """
        self._enforce_size_limit(raw_bytes)

        sha256_hex = self._hash_raw(raw_bytes)
        logger.info(
            "dsp.pipeline.start",
            input_bytes=len(raw_bytes),
            sha256=sha256_hex,
        )

        signal, native_sr = self._load_audio(raw_bytes)
        signal = self._normalise(signal, native_sr)
        self._enforce_max_duration(signal)

        signal, speech_ratio = self._apply_vad(signal)

        duration_sec = len(signal) / self._cfg.target_sample_rate
        if duration_sec < self._cfg.min_speech_duration_sec:
            raise AudioTooShortError(
                f"Speech duration {duration_sec:.2f}s is below the "
                f"{self._cfg.min_speech_duration_sec}s minimum.",
                detail=f"sha256={sha256_hex}",
            )

        signal = self._pre_emphasis(signal)
        mel = self._extract_mel(signal)

        logger.info(
            "dsp.pipeline.done",
            duration_sec=round(duration_sec, 3),
            speech_ratio=round(speech_ratio, 3),
            mel_shape=mel.shape,
            sha256=sha256_hex,
        )

        return ProcessedAudio(
            signal=signal,
            sample_rate=self._cfg.target_sample_rate,
            mel_spectrogram=mel,
            speech_ratio=speech_ratio,
            duration_sec=duration_sec,
            sha256_hex=sha256_hex,
        )

    # ------------------------------------------------------------------
    # Individual pipeline stages (public for testing / advanced callers)
    # ------------------------------------------------------------------

    def load_audio_from_bytes(self, raw_bytes: bytes) -> tuple[np.ndarray, int]:
        """Decode raw bytes into a float32 waveform.

        Args:
            raw_bytes: Audio file content.

        Returns:
            Tuple of ``(signal, sample_rate)`` where ``signal`` is a 1-D
            ``float32`` numpy array and ``sample_rate`` is the native rate
            in Hz.

        Raises:
            AudioLoadError: If decoding fails for any reason.
        """
        self._enforce_size_limit(raw_bytes)
        return self._load_audio(raw_bytes)

    def normalise(self, signal: np.ndarray, native_sr: int) -> np.ndarray:
        """Resample to target rate and downmix to mono.

        Args:
            signal: Raw decoded waveform (may be stereo/multi-channel).
            native_sr: Original sample rate in Hz.

        Returns:
            Mono float32 array at ``self._cfg.target_sample_rate``.
        """
        return self._normalise(signal, native_sr)

    def apply_vad(self, signal: np.ndarray) -> tuple[np.ndarray, float]:
        """Remove non-speech frames via WebRTC VAD.

        Args:
            signal: Mono float32 waveform at the target sample rate.

        Returns:
            Tuple of ``(speech_signal, speech_ratio)`` where
            ``speech_ratio`` is the fraction of frames classified as speech.

        Raises:
            VADError: If no speech is detected.
        """
        return self._apply_vad(signal)

    def extract_mel(self, signal: np.ndarray) -> np.ndarray:
        """Compute Mel-Filterbank spectrogram.

        Args:
            signal: Pre-emphasised mono float32 waveform at the target
                sample rate.

        Returns:
            Log-scaled Mel-Filterbank matrix of shape
            ``(n_mels, time_frames)``, dtype ``float32``.
        """
        return self._extract_mel(signal)

    # ------------------------------------------------------------------
    # Private implementation
    # ------------------------------------------------------------------

    def _validate_settings(self) -> None:
        """Sanity-check config values that WebRTC VAD is strict about."""
        if self._cfg.vad_frame_duration_ms not in self._VALID_VAD_FRAME_MS:
            raise ValueError(
                f"vad_frame_duration_ms must be one of {self._VALID_VAD_FRAME_MS}, "
                f"got {self._cfg.vad_frame_duration_ms}"
            )

    @staticmethod
    def _build_vad(aggressiveness: int) -> webrtcvad.Vad:
        """Construct a WebRTC VAD instance.

        Args:
            aggressiveness: Integer 0–3 controlling how aggressively non-speech
                is filtered.
        """
        vad = webrtcvad.Vad()
        vad.set_mode(aggressiveness)
        return vad

    def _enforce_size_limit(self, raw_bytes: bytes) -> None:
        """Reject uploads that exceed the configured byte ceiling."""
        if len(raw_bytes) > self._cfg.max_audio_bytes:
            raise AudioFormatError(
                f"Input size {len(raw_bytes)} bytes exceeds the "
                f"{self._cfg.max_audio_bytes} byte limit.",
            )

    def _enforce_max_duration(self, signal: np.ndarray) -> None:
        """Truncate or reject audio that exceeds the max-duration ceiling."""
        max_samples = int(self._cfg.max_audio_duration_sec * self._cfg.target_sample_rate)
        if len(signal) > max_samples:
            raise AudioFormatError(
                f"Audio duration {len(signal) / self._cfg.target_sample_rate:.1f}s "
                f"exceeds the {self._cfg.max_audio_duration_sec}s limit.",
            )

    @staticmethod
    def _hash_raw(raw_bytes: bytes) -> str:
        """Return the SHA-256 hex digest of arbitrary bytes.

        This is computed **before** any transformation to anchor the forensic
        chain of custody to the exact payload the client uploaded.
        """
        return hashlib.sha256(raw_bytes).hexdigest()

    # -- Loading --------------------------------------------------------

    def _load_audio(self, raw_bytes: bytes) -> tuple[np.ndarray, int]:
        """Decode audio bytes using soundfile (libsndfile), with a librosa
        fallback for formats like MP3 that libsndfile doesn't handle.

        Returns:
            ``(signal, sample_rate)`` — signal is always float32.
        """
        signal, sr = self._try_soundfile(raw_bytes)
        if signal is not None:
            return signal, sr

        signal, sr = self._try_librosa(raw_bytes)
        if signal is not None:
            return signal, sr

        raise AudioLoadError(
            "Unable to decode audio. Supported formats: WAV, FLAC, OGG, MP3.",
            detail=f"input_size={len(raw_bytes)}",
        )

    @staticmethod
    def _try_soundfile(raw_bytes: bytes) -> tuple[np.ndarray | None, int]:
        """Attempt decoding with soundfile (WAV, FLAC, OGG Vorbis)."""
        try:
            buf = io.BytesIO(raw_bytes)
            signal, sr = sf.read(buf, dtype="float32", always_2d=False)
            return signal, sr
        except Exception:  # noqa: BLE001 — soundfile can throw many types
            return None, 0

    @staticmethod
    def _try_librosa(raw_bytes: bytes) -> tuple[np.ndarray | None, int]:
        """Attempt decoding with librosa (delegates to audioread / ffmpeg)."""
        try:
            buf = io.BytesIO(raw_bytes)
            signal, sr = librosa.load(buf, sr=None, mono=False)
            return signal.astype(np.float32), sr
        except Exception:  # noqa: BLE001
            return None, 0

    # -- Normalisation --------------------------------------------------

    def _normalise(self, signal: np.ndarray, native_sr: int) -> np.ndarray:
        """Downmix to mono and resample to the canonical rate.

        Steps:
        1. If multi-channel, average across channels (energy-preserving
           downmix).
        2. If native sample rate differs from target, resample via librosa
           (high-quality Kaiser-best resampler).
        3. Ensure float32 dtype and contiguous memory layout.
        """
        # Downmix to mono
        if signal.ndim > 1:
            signal = np.mean(signal, axis=0)

        # Resample if needed
        if native_sr != self._cfg.target_sample_rate:
            signal = librosa.resample(
                signal,
                orig_sr=native_sr,
                target_sr=self._cfg.target_sample_rate,
                res_type="kaiser_best",
            )

        return np.ascontiguousarray(signal, dtype=np.float32)

    # -- Pre-emphasis ---------------------------------------------------

    def _pre_emphasis(self, signal: np.ndarray) -> np.ndarray:
        """Apply a first-order high-pass pre-emphasis filter.

        ``y[n] = x[n] - coeff * x[n-1]``

        This boosts high-frequency energy, compensating for the natural
        spectral roll-off of human speech and improving formant resolution
        for downstream models.

        Args:
            signal: Mono float32 waveform.

        Returns:
            Filtered waveform of the same length and dtype.
        """
        coeff = self._cfg.pre_emphasis_coeff
        if coeff == 0.0:
            return signal

        emphasised = np.empty_like(signal)
        emphasised[0] = signal[0]
        emphasised[1:] = signal[1:] - coeff * signal[:-1]
        return emphasised

    # -- VAD ------------------------------------------------------------

    def _apply_vad(self, signal: np.ndarray) -> tuple[np.ndarray, float]:
        """Segment audio into speech / non-speech and discard silence.

        WebRTC VAD operates on **16-bit PCM at 8/16/32/48 kHz** so we
        temporarily quantise the float32 waveform, run VAD frame-by-frame,
        then concatenate the speech-only frames from the original float signal.

        Returns:
            ``(speech_signal, speech_ratio)``

        Raises:
            VADError: When zero speech frames are found.
        """
        sr = self._cfg.target_sample_rate
        frame_ms = self._cfg.vad_frame_duration_ms
        frame_samples = int(sr * frame_ms / 1000)

        # Quantise to 16-bit PCM for WebRTC VAD
        pcm_signal = self._float_to_pcm16(signal)

        total_frames = 0
        speech_frames: list[np.ndarray] = []

        for start in range(0, len(signal) - frame_samples + 1, frame_samples):
            total_frames += 1
            pcm_frame = pcm_signal[start * 2 : (start + frame_samples) * 2]

            try:
                is_speech = self._vad.is_speech(pcm_frame, sr)
            except Exception as exc:
                raise VADError(
                    "WebRTC VAD frame analysis failed.",
                    detail=str(exc),
                ) from exc

            if is_speech:
                speech_frames.append(signal[start : start + frame_samples])

        if not speech_frames:
            raise VADError("No speech detected in the audio.")

        speech_signal = np.concatenate(speech_frames).astype(np.float32)
        speech_ratio = len(speech_frames) / total_frames if total_frames else 0.0

        return speech_signal, speech_ratio

    @staticmethod
    def _float_to_pcm16(signal: np.ndarray) -> bytes:
        """Convert a float32 [-1.0, 1.0] waveform to raw 16-bit little-endian PCM bytes.

        Clipping is applied to guard against samples outside the normalised range.
        """
        clipped = np.clip(signal, -1.0, 1.0)
        pcm_array = (clipped * 32767).astype(np.int16)
        return pcm_array.tobytes()

    # -- Feature extraction ---------------------------------------------

    def _extract_mel(self, signal: np.ndarray) -> np.ndarray:
        """Compute a log-scaled Mel-Filterbank spectrogram.

        The output is suitable for direct ingestion by ECAPA-TDNN and most
        modern speaker-verification backends.

        Returns:
            ``float32`` array of shape ``(n_mels, time_frames)``.
        """
        mel = librosa.feature.melspectrogram(
            y=signal,
            sr=self._cfg.target_sample_rate,
            n_fft=self._cfg.n_fft,
            hop_length=self._cfg.hop_length,
            win_length=self._cfg.win_length,
            n_mels=self._cfg.n_mels,
            fmax=self._cfg.target_sample_rate // 2,
        )

        # Log-scale with a small floor to avoid log(0)
        log_mel = np.log(np.maximum(mel, 1e-10))

        return log_mel.astype(np.float32)
