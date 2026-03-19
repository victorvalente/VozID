"""Tier 3: Async forensic anti-spoofing scanner.

Runs deeper analysis in the background (thread pool) looking for:
- Compression artifact patterns (double compression detection)
- Temporal jitter anomalies
- Spectral consistency analysis

Results are fire-and-forget; they do not block the verification response.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from vozid.common.logging import get_logger
from vozid.core.antispoof._protocols import AsyncAntiSpoofCheck
from vozid.core.antispoof._types import CheckResult, SpoofVerdict, TierName

if TYPE_CHECKING:
    from vozid.core.dsp import ProcessedAudio

logger = get_logger(__name__)


class ForensicScanner(AsyncAntiSpoofCheck):
    """Tier 3 asynchronous forensic anti-spoofing scanner.

    Runs computationally expensive analysis in a thread pool
    via ``asyncio.run_in_executor``.
    """

    @property
    def check_name(self) -> str:
        return "forensic_scanner"

    @property
    def tier(self) -> TierName:
        return TierName.TIER3_FORENSIC

    async def run_async(self, audio: ProcessedAudio) -> CheckResult:
        """Run forensic analysis asynchronously."""
        import asyncio

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._analyse, audio)

    def _analyse(self, audio: ProcessedAudio) -> CheckResult:
        """Run all forensic checks synchronously (called in thread pool)."""
        start = time.perf_counter()
        anomalies: list[str] = []

        try:
            # Check 1: Double compression detection
            dc_score = self._detect_double_compression(audio.signal, audio.sample_rate)
            if dc_score > 0.7:
                anomalies.append("double_compression")

            # Check 2: Temporal jitter analysis
            jitter_score = self._analyse_temporal_jitter(audio.signal, audio.sample_rate)
            if jitter_score > 0.6:
                anomalies.append("temporal_jitter")

            # Check 3: Spectral consistency
            consistency = self._check_spectral_consistency(audio.signal, audio.sample_rate)
            if consistency < 0.4:
                anomalies.append("spectral_inconsistency")

            if len(anomalies) >= 2:
                verdict = SpoofVerdict.SPOOF
            elif len(anomalies) == 1:
                verdict = SpoofVerdict.INCONCLUSIVE
            else:
                verdict = SpoofVerdict.GENUINE

            confidence = 1.0 - (len(anomalies) / 3.0)

        except Exception as exc:
            logger.warning("antispoof.tier3.error", error=str(exc))
            return CheckResult(
                check_name=self.check_name,
                tier=self.tier,
                verdict=SpoofVerdict.ERROR,
                confidence=0.0,
                latency_ms=(time.perf_counter() - start) * 1000,
                details={"error": str(exc)},
            )

        return CheckResult(
            check_name=self.check_name,
            tier=self.tier,
            verdict=verdict,
            confidence=confidence,
            latency_ms=(time.perf_counter() - start) * 1000,
            details={
                "anomalies": anomalies,
                "double_compression_score": round(dc_score, 4),
                "jitter_score": round(jitter_score, 4),
                "spectral_consistency": round(consistency, 4),
            },
        )

    @staticmethod
    def _detect_double_compression(signal: np.ndarray, sample_rate: int) -> float:
        """Detect double compression artifacts via spectral band energy analysis.

        Returns a score [0, 1] where higher indicates likely double compression.
        """
        import librosa

        # Compute STFT
        stft = np.abs(librosa.stft(signal, n_fft=2048, hop_length=512))

        # Look for band energy gaps typical of re-encoding
        band_energies = np.mean(stft, axis=1)
        if len(band_energies) < 10:
            return 0.0

        # Compute coefficient of variation across frequency bands
        mean_energy = np.mean(band_energies)
        if mean_energy < 1e-10:
            return 0.0

        cv = float(np.std(band_energies) / mean_energy)
        # High CV may indicate compression artifacts
        return float(np.clip(cv / 3.0, 0.0, 1.0))

    @staticmethod
    def _analyse_temporal_jitter(signal: np.ndarray, sample_rate: int) -> float:
        """Analyse temporal jitter in frame energies.

        Returns a score [0, 1] where higher indicates anomalous jitter.
        """
        frame_size = int(sample_rate * 0.025)  # 25ms frames
        hop = int(sample_rate * 0.010)  # 10ms hop

        energies: list[float] = []
        for start in range(0, len(signal) - frame_size, hop):
            frame = signal[start : start + frame_size]
            energies.append(float(np.sum(frame**2)))

        if len(energies) < 3:
            return 0.0

        # Compute energy deltas
        deltas = np.diff(energies)
        if np.std(deltas) < 1e-10:
            return 0.0

        # Normalised jitter: ratio of delta variance to mean energy
        mean_energy = np.mean(energies)
        if mean_energy < 1e-10:
            return 0.0

        jitter = float(np.std(deltas) / mean_energy)
        return float(np.clip(jitter, 0.0, 1.0))

    @staticmethod
    def _check_spectral_consistency(signal: np.ndarray, sample_rate: int) -> float:
        """Check spectral consistency across time windows.

        Returns a score [0, 1] where higher indicates more consistent
        (natural) spectral characteristics.
        """
        import librosa

        # Split signal into overlapping windows
        window_size = int(sample_rate * 0.5)  # 500ms windows
        hop = int(sample_rate * 0.25)

        spectra: list[np.ndarray] = []
        for start in range(0, len(signal) - window_size, hop):
            window = signal[start : start + window_size]
            spectrum = np.abs(np.fft.rfft(window))
            if np.sum(spectrum) > 1e-10:
                spectrum = spectrum / np.sum(spectrum)  # normalise
            spectra.append(spectrum)

        if len(spectra) < 2:
            return 1.0

        # Compute average pairwise correlation
        correlations: list[float] = []
        for i in range(len(spectra) - 1):
            min_len = min(len(spectra[i]), len(spectra[i + 1]))
            corr = float(np.corrcoef(spectra[i][:min_len], spectra[i + 1][:min_len])[0, 1])
            if not np.isnan(corr):
                correlations.append(corr)

        if not correlations:
            return 1.0

        return float(np.clip(np.mean(correlations), 0.0, 1.0))
