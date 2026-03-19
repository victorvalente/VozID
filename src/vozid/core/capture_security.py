"""Point-of-capture security — attestation and environment analysis.

Provides two independent security signals:

1. **Cryptographic attestation** — validates platform-specific device
   attestation tokens (Apple App Attest, Google Play Integrity, WebAuthn).
   Currently provides stub interfaces; actual platform API integration
   requires vendor credentials and is a follow-up.

2. **Environment analysis** — non-cryptographic heuristics examining
   the recording environment (SNR estimation, spectral consistency,
   codec metadata) to detect anomalies that suggest replay, synthesis,
   or adversarial recording conditions.

Combined verdict logic
----------------------
* Attestation valid → ``TRUSTED``
* Attestation invalid → ``REJECTED``
* No attestation + 0 anomalies → ``PLAUSIBLE``
* No attestation + 1–2 anomalies → ``SUSPICIOUS``
* No attestation + 3+ anomalies → ``REJECTED``
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vozid.common.logging import get_logger

if TYPE_CHECKING:
    from config.settings import CaptureSecuritySettings
    from vozid.core.dsp import ProcessedAudio

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AttestationPlatform(enum.Enum):
    """Supported device attestation platforms."""

    APPLE_APP_ATTEST = "APPLE_APP_ATTEST"
    GOOGLE_PLAY_INTEGRITY = "GOOGLE_PLAY_INTEGRITY"
    WEBAUTHN = "WEBAUTHN"


class CaptureVerdict(enum.Enum):
    """Capture security assessment outcome."""

    TRUSTED = "TRUSTED"
    PLAUSIBLE = "PLAUSIBLE"
    SUSPICIOUS = "SUSPICIOUS"
    REJECTED = "REJECTED"


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AttestationResult:
    """Outcome of a platform attestation check."""

    platform: AttestationPlatform
    is_valid: bool
    device_integrity: bool
    app_integrity: bool
    timestamp: str
    detail: str
    _metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EnvironmentFingerprint:
    """Non-cryptographic environment analysis results."""

    background_noise_profile: str
    estimated_snr_db: float
    spectral_consistency_score: float
    codec_consistency: bool
    sample_rate_native: int
    channel_count_native: int
    anomaly_flags: tuple[str, ...]
    _metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CaptureSecurityResult:
    """Combined capture security assessment."""

    verdict: CaptureVerdict
    attestation: AttestationResult | None
    environment: EnvironmentFingerprint | None
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_evidence_dict(self) -> dict[str, Any]:
        """Serialise for audit receipt evidence."""
        result: dict[str, Any] = {
            "capture_verdict": self.verdict.value,
            "capture_confidence": round(self.confidence, 4),
        }
        if self.attestation is not None:
            result["attestation"] = {
                "platform": self.attestation.platform.value,
                "is_valid": self.attestation.is_valid,
                "device_integrity": self.attestation.device_integrity,
                "app_integrity": self.attestation.app_integrity,
            }
        if self.environment is not None:
            result["environment"] = {
                "estimated_snr_db": round(self.environment.estimated_snr_db, 2),
                "spectral_consistency": round(self.environment.spectral_consistency_score, 4),
                "anomaly_flags": list(self.environment.anomaly_flags),
            }
        return result


# ---------------------------------------------------------------------------
# Attestation validator (stub interfaces)
# ---------------------------------------------------------------------------


class AttestationValidator:
    """Platform-specific device attestation validation.

    Currently provides stub implementations that always return
    ``is_valid=False`` with a clear indication that the platform
    API integration is pending.
    """

    def validate(
        self,
        token: str,
        platform: AttestationPlatform,
    ) -> AttestationResult:
        """Validate an attestation token for the given platform."""
        import datetime

        if platform is AttestationPlatform.APPLE_APP_ATTEST:
            return self._validate_apple(token)
        elif platform is AttestationPlatform.GOOGLE_PLAY_INTEGRITY:
            return self._validate_google(token)
        else:
            return self._validate_webauthn(token)

    def _validate_apple(self, token: str) -> AttestationResult:
        import datetime

        logger.info("capture_security.attestation.apple_stub")
        return AttestationResult(
            platform=AttestationPlatform.APPLE_APP_ATTEST,
            is_valid=False,
            device_integrity=False,
            app_integrity=False,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            detail="Apple App Attest integration pending — stub returns invalid.",
        )

    def _validate_google(self, token: str) -> AttestationResult:
        import datetime

        logger.info("capture_security.attestation.google_stub")
        return AttestationResult(
            platform=AttestationPlatform.GOOGLE_PLAY_INTEGRITY,
            is_valid=False,
            device_integrity=False,
            app_integrity=False,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            detail="Google Play Integrity integration pending — stub returns invalid.",
        )

    def _validate_webauthn(self, token: str) -> AttestationResult:
        import datetime

        logger.info("capture_security.attestation.webauthn_stub")
        return AttestationResult(
            platform=AttestationPlatform.WEBAUTHN,
            is_valid=False,
            device_integrity=False,
            app_integrity=False,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            detail="WebAuthn integration pending — stub returns invalid.",
        )


# ---------------------------------------------------------------------------
# Environment analyser
# ---------------------------------------------------------------------------


class EnvironmentAnalyser:
    """Non-cryptographic recording environment analysis.

    Analyses the audio signal for anomalies that may indicate
    replay, synthesis, or adversarial recording conditions.
    """

    def __init__(self, settings: CaptureSecuritySettings) -> None:
        self._cfg = settings

    def analyse(self, audio: ProcessedAudio) -> EnvironmentFingerprint:
        """Analyse the recording environment."""
        anomalies: list[str] = []

        # SNR estimation via spectral subtraction
        snr_db = self._estimate_snr(audio.signal, audio.sample_rate)
        if snr_db < self._cfg.snr_suspicious_threshold_db:
            anomalies.append("low_snr")

        # Spectral consistency
        consistency = self._check_spectral_consistency(audio.signal, audio.sample_rate)
        if consistency < 0.5:
            anomalies.append("spectral_inconsistency")

        # Background noise profile
        noise_profile = self._classify_noise(audio.signal, audio.sample_rate)
        if noise_profile == "synthetic":
            anomalies.append("synthetic_noise")

        return EnvironmentFingerprint(
            background_noise_profile=noise_profile,
            estimated_snr_db=snr_db,
            spectral_consistency_score=consistency,
            codec_consistency=True,  # placeholder
            sample_rate_native=audio.sample_rate,
            channel_count_native=1,
            anomaly_flags=tuple(anomalies),
        )

    @staticmethod
    def _estimate_snr(signal: np.ndarray, sample_rate: int) -> float:
        """Estimate SNR using frame-level energy analysis.

        Returns estimated SNR in dB.
        """
        frame_size = int(sample_rate * 0.025)  # 25ms
        hop = int(sample_rate * 0.010)

        energies: list[float] = []
        for start in range(0, len(signal) - frame_size, hop):
            frame = signal[start : start + frame_size]
            energies.append(float(np.sum(frame**2) / frame_size))

        if not energies or max(energies) < 1e-10:
            return 0.0

        sorted_energies = sorted(energies)
        n = len(sorted_energies)

        # Noise estimate: bottom 10% of frames
        noise_frames = sorted_energies[: max(1, n // 10)]
        noise_power = np.mean(noise_frames)

        # Signal estimate: top 50% of frames
        signal_frames = sorted_energies[n // 2 :]
        signal_power = np.mean(signal_frames)

        if noise_power < 1e-15:
            return 60.0  # very clean signal

        snr = 10 * np.log10(signal_power / noise_power)
        return float(np.clip(snr, -10.0, 60.0))

    @staticmethod
    def _check_spectral_consistency(signal: np.ndarray, sample_rate: int) -> float:
        """Check spectral envelope consistency across frames.

        Returns a score [0, 1] where 1 is highly consistent (natural).
        """
        window_size = int(sample_rate * 0.1)  # 100ms windows
        hop = int(sample_rate * 0.05)

        spectra: list[np.ndarray] = []
        for start in range(0, len(signal) - window_size, hop):
            window = signal[start : start + window_size]
            spectrum = np.abs(np.fft.rfft(window))
            total = np.sum(spectrum)
            if total > 1e-10:
                spectra.append(spectrum / total)

        if len(spectra) < 2:
            return 1.0

        # Pairwise cosine similarity between consecutive spectra
        similarities: list[float] = []
        for i in range(len(spectra) - 1):
            min_len = min(len(spectra[i]), len(spectra[i + 1]))
            a, b = spectra[i][:min_len], spectra[i + 1][:min_len]
            dot = np.dot(a, b)
            norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
            if norm_a > 1e-10 and norm_b > 1e-10:
                similarities.append(float(dot / (norm_a * norm_b)))

        if not similarities:
            return 1.0

        return float(np.clip(np.mean(similarities), 0.0, 1.0))

    @staticmethod
    def _classify_noise(signal: np.ndarray, sample_rate: int) -> str:
        """Classify background noise as natural or synthetic.

        Uses spectral flatness: natural noise tends to have higher
        flatness; synthetic/generated noise often has spectral peaks.
        """
        import librosa

        flatness = librosa.feature.spectral_flatness(y=signal)
        mean_flatness = float(np.mean(flatness))

        # Very uniform spectral flatness across time can indicate synthesis
        flatness_std = float(np.std(flatness))

        if mean_flatness > 0.8 and flatness_std < 0.05:
            return "synthetic"
        return "natural"


# ---------------------------------------------------------------------------
# Manager (orchestrator)
# ---------------------------------------------------------------------------


class CaptureSecurityManager:
    """Orchestrates attestation validation and environment analysis.

    Runs attestation (if token provided) and environment analysis
    and produces a combined verdict.
    """

    def __init__(self, settings: CaptureSecuritySettings) -> None:
        self._cfg = settings
        self._attestation_validator = AttestationValidator()
        self._environment_analyser = EnvironmentAnalyser(settings)

    def assess(
        self,
        audio: ProcessedAudio,
        attestation_token: str | None = None,
        attestation_platform: AttestationPlatform | None = None,
    ) -> CaptureSecurityResult:
        """Run capture security assessment.

        Args:
            audio: Pre-processed audio.
            attestation_token: Optional device attestation token.
            attestation_platform: Platform for the attestation token.

        Returns:
            Combined capture security result.
        """
        attestation: AttestationResult | None = None
        environment: EnvironmentFingerprint | None = None

        # Run attestation if token provided
        if attestation_token and attestation_platform:
            attestation = self._attestation_validator.validate(
                attestation_token, attestation_platform,
            )

        # Run environment analysis if enabled
        if self._cfg.environment_analysis_enabled:
            environment = self._environment_analyser.analyse(audio)

        # Determine verdict
        verdict, confidence = self._compute_verdict(attestation, environment)

        logger.info(
            "capture_security.assess",
            verdict=verdict.value,
            confidence=round(confidence, 4),
            has_attestation=attestation is not None,
            anomaly_count=len(environment.anomaly_flags) if environment else 0,
        )

        result = CaptureSecurityResult(
            verdict=verdict,
            attestation=attestation,
            environment=environment,
            confidence=confidence,
        )

        return CaptureSecurityResult(
            verdict=verdict,
            attestation=attestation,
            environment=environment,
            confidence=confidence,
            evidence=result.to_evidence_dict(),
        )

    def _compute_verdict(
        self,
        attestation: AttestationResult | None,
        environment: EnvironmentFingerprint | None,
    ) -> tuple[CaptureVerdict, float]:
        """Apply decision logic to produce verdict and confidence.

        * Attestation valid → TRUSTED (1.0)
        * Attestation invalid → REJECTED (0.0)
        * No attestation + 0 anomalies → PLAUSIBLE (0.8)
        * No attestation + 1–2 anomalies → SUSPICIOUS (0.4)
        * No attestation + 3+ anomalies → REJECTED (0.1)
        """
        if attestation is not None:
            if attestation.is_valid:
                return CaptureVerdict.TRUSTED, 1.0
            return CaptureVerdict.REJECTED, 0.0

        anomaly_count = len(environment.anomaly_flags) if environment else 0

        if anomaly_count == 0:
            return CaptureVerdict.PLAUSIBLE, 0.8
        elif anomaly_count <= self._cfg.max_anomaly_flags_plausible:
            return CaptureVerdict.SUSPICIOUS, 0.4
        else:
            return CaptureVerdict.REJECTED, 0.1
