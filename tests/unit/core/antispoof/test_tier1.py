"""Tests for Tier 1 spectral anti-spoofing check."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config.settings import AntiSpoofSettings
from vozid.core.antispoof._types import SpoofVerdict, TierName
from vozid.core.antispoof.tier1_spectral import SpectralAntiSpoofCheck, SpectralFeatureExtractor
from vozid.core.dsp import ProcessedAudio


@pytest.fixture()
def fake_audio() -> ProcessedAudio:
    rng = np.random.default_rng(42)
    signal = rng.standard_normal(16000).astype(np.float32)
    mel = np.zeros((80, 100), dtype=np.float32)
    return ProcessedAudio(
        signal=signal,
        sample_rate=16000,
        mel_spectrogram=mel,
        speech_ratio=0.9,
        duration_sec=1.0,
        sha256_hex="abc123",
    )


class TestSpectralFeatureExtractor:
    def test_extract_returns_float_array(self, fake_audio: ProcessedAudio) -> None:
        extractor = SpectralFeatureExtractor()
        features = extractor.extract(fake_audio.signal, fake_audio.sample_rate)
        assert features.dtype == np.float32
        assert features.ndim == 1
        assert len(features) == 10  # 5 features × 2 stats each

    def test_extract_non_zero(self, fake_audio: ProcessedAudio) -> None:
        extractor = SpectralFeatureExtractor()
        features = extractor.extract(fake_audio.signal, fake_audio.sample_rate)
        assert np.any(features != 0)


class TestSpectralAntiSpoofCheck:
    def test_check_name(self) -> None:
        settings = AntiSpoofSettings()
        check = SpectralAntiSpoofCheck(settings)
        assert check.check_name == "spectral_classifier"

    def test_tier(self) -> None:
        settings = AntiSpoofSettings()
        check = SpectralAntiSpoofCheck(settings)
        assert check.tier is TierName.TIER1_SPECTRAL

    def test_not_loaded_initially(self) -> None:
        settings = AntiSpoofSettings()
        check = SpectralAntiSpoofCheck(settings)
        assert check.is_loaded is False

    def test_run_with_mocked_classifier_genuine(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_threshold=0.5)
        check = SpectralAntiSpoofCheck(settings)

        # Inject a fake classifier
        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.8, 0.2]])
        check._classifier = mock_clf

        result = check.run(fake_audio)
        assert result.verdict is SpoofVerdict.GENUINE
        assert result.confidence == 0.8
        assert result.latency_ms > 0

    def test_run_with_mocked_classifier_spoof(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_threshold=0.5)
        check = SpectralAntiSpoofCheck(settings)

        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.3, 0.7]])
        check._classifier = mock_clf

        result = check.run(fake_audio)
        assert result.verdict is SpoofVerdict.SPOOF
        assert result.confidence == 0.3

    def test_run_without_model_path_returns_error(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_model_path=None)
        check = SpectralAntiSpoofCheck(settings)

        from vozid.common.exceptions import AntiSpoofError

        with pytest.raises(AntiSpoofError, match="classifier model path"):
            check.run(fake_audio)

    def test_threshold_boundary(self, fake_audio: ProcessedAudio) -> None:
        """Score exactly at threshold → GENUINE."""
        settings = AntiSpoofSettings(tier1_threshold=0.5)
        check = SpectralAntiSpoofCheck(settings)

        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.5, 0.5]])
        check._classifier = mock_clf

        result = check.run(fake_audio)
        assert result.verdict is SpoofVerdict.GENUINE
