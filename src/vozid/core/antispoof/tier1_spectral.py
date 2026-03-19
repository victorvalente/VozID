"""Tier 1: Fast spectral anti-spoofing checks (< 50ms target).

Extracts hand-crafted spectral features and classifies via a
pre-trained scikit-learn GMM/SVM model loaded from a joblib file.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from vozid.common.exceptions import AntiSpoofError
from vozid.common.logging import get_logger
from vozid.core.antispoof._protocols import AntiSpoofCheck
from vozid.core.antispoof._types import CheckResult, SpoofVerdict, TierName

if TYPE_CHECKING:
    from config.settings import AntiSpoofSettings
    from vozid.core.dsp import ProcessedAudio

logger = get_logger(__name__)


class _ClassifierProtocol:
    """Structural-typing stub for a scikit-learn classifier."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...  # noqa: N803


class SpectralFeatureExtractor:
    """Extract hand-crafted spectral features for anti-spoofing.

    Features: spectral centroid, spectral rolloff, spectral flatness,
    zero-crossing rate, RMS energy, and their statistics.
    """

    def extract(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract a 1-D feature vector from a waveform."""
        import librosa

        features: list[float] = []

        # Spectral centroid
        centroid = librosa.feature.spectral_centroid(y=signal, sr=sample_rate)
        features.extend([float(np.mean(centroid)), float(np.std(centroid))])

        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sample_rate)
        features.extend([float(np.mean(rolloff)), float(np.std(rolloff))])

        # Spectral flatness
        flatness = librosa.feature.spectral_flatness(y=signal)
        features.extend([float(np.mean(flatness)), float(np.std(flatness))])

        # Zero-crossing rate
        zcr = librosa.feature.zero_crossing_rate(signal)
        features.extend([float(np.mean(zcr)), float(np.std(zcr))])

        # RMS energy
        rms = librosa.feature.rms(y=signal)
        features.extend([float(np.mean(rms)), float(np.std(rms))])

        return np.array(features, dtype=np.float32)


class SpectralAntiSpoofCheck(AntiSpoofCheck):
    """Tier 1 classifier-based anti-spoofing check.

    Lazy-loads a scikit-learn classifier from a joblib file and
    applies it to spectral features extracted from the audio.
    """

    def __init__(self, settings: AntiSpoofSettings) -> None:
        self._cfg = settings
        self._extractor = SpectralFeatureExtractor()
        self._classifier: _ClassifierProtocol | None = None
        self._lock = threading.Lock()

    @property
    def check_name(self) -> str:
        return "spectral_classifier"

    @property
    def tier(self) -> TierName:
        return TierName.TIER1_SPECTRAL

    @property
    def is_loaded(self) -> bool:
        return self._classifier is not None

    def load_model(self) -> None:
        self._ensure_classifier()

    def run(self, audio: ProcessedAudio) -> CheckResult:
        """Extract spectral features and classify."""
        start = time.perf_counter()

        try:
            classifier = self._ensure_classifier()
            features = self._extractor.extract(audio.signal, audio.sample_rate)
            proba = classifier.predict_proba(features.reshape(1, -1))

            # Assume binary classifier: [genuine_prob, spoof_prob]
            genuine_prob = float(proba[0][0])
            confidence = genuine_prob

            if confidence >= self._cfg.tier1_threshold:
                verdict = SpoofVerdict.GENUINE
            else:
                verdict = SpoofVerdict.SPOOF

        except AntiSpoofError:
            raise
        except Exception as exc:
            logger.warning("antispoof.tier1.error", error=str(exc))
            return CheckResult(
                check_name=self.check_name,
                tier=self.tier,
                verdict=SpoofVerdict.ERROR,
                confidence=0.0,
                latency_ms=(time.perf_counter() - start) * 1000,
                details={"error": str(exc)},
            )

        latency_ms = (time.perf_counter() - start) * 1000
        return CheckResult(
            check_name=self.check_name,
            tier=self.tier,
            verdict=verdict,
            confidence=confidence,
            latency_ms=latency_ms,
        )

    def _ensure_classifier(self) -> _ClassifierProtocol:
        if self._classifier is not None:
            return self._classifier

        with self._lock:
            if self._classifier is not None:
                return self._classifier

            if self._cfg.tier1_model_path is None:
                raise AntiSpoofError(
                    "Tier 1 anti-spoofing requires a classifier model path "
                    "(VOZID_AS_TIER1_MODEL_PATH).",
                )

            try:
                import joblib

                self._classifier = joblib.load(self._cfg.tier1_model_path)
            except Exception as exc:
                raise AntiSpoofError(
                    f"Failed to load Tier 1 classifier from "
                    f"'{self._cfg.tier1_model_path}'.",
                    detail=str(exc),
                ) from exc

            logger.info(
                "antispoof.tier1.model.loaded",
                path=self._cfg.tier1_model_path,
            )
            return self._classifier  # type: ignore[return-value]
