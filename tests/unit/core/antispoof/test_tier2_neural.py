"""Tests for Tier 2 neural anti-spoofing check."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from config.settings import AntiSpoofSettings
from vozid.core.antispoof._types import SpoofVerdict, TierName
from vozid.core.antispoof.tier2_neural import DeepAntiSpoofCheck
from vozid.core.dsp import ProcessedAudio


@pytest.fixture()
def fake_audio() -> ProcessedAudio:
    signal = np.zeros(16000, dtype=np.float32)
    mel = np.zeros((80, 100), dtype=np.float32)
    return ProcessedAudio(
        signal=signal,
        sample_rate=16000,
        mel_spectrogram=mel,
        speech_ratio=0.9,
        duration_sec=1.0,
        sha256_hex="abc123",
    )


class TestDeepAntiSpoofCheck:
    def test_check_name(self) -> None:
        check = DeepAntiSpoofCheck(AntiSpoofSettings())
        assert check.check_name == "deep_neural_classifier"

    def test_tier(self) -> None:
        check = DeepAntiSpoofCheck(AntiSpoofSettings())
        assert check.tier is TierName.TIER2_NEURAL

    def test_not_loaded_initially(self) -> None:
        check = DeepAntiSpoofCheck(AntiSpoofSettings())
        assert check.is_loaded is False

    def test_run_genuine_with_mocked_model(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier2_threshold=0.5)
        check = DeepAntiSpoofCheck(settings)

        # Mock model and processor
        mock_processor = MagicMock()
        mock_processor.return_value = {"input_values": torch.zeros(1, 16000)}

        mock_outputs = MagicMock()
        mock_outputs.logits = torch.tensor([[2.0, -1.0]])  # genuine > spoof
        mock_model = MagicMock()
        mock_model.return_value = mock_outputs

        check._model = mock_model
        check._processor = mock_processor

        result = check.run(fake_audio)
        assert result.verdict is SpoofVerdict.GENUINE
        assert result.confidence > 0.5

    def test_run_spoof_with_mocked_model(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier2_threshold=0.5)
        check = DeepAntiSpoofCheck(settings)

        mock_processor = MagicMock()
        mock_processor.return_value = {"input_values": torch.zeros(1, 16000)}

        mock_outputs = MagicMock()
        mock_outputs.logits = torch.tensor([[-1.0, 2.0]])  # spoof > genuine
        mock_model = MagicMock()
        mock_model.return_value = mock_outputs

        check._model = mock_model
        check._processor = mock_processor

        result = check.run(fake_audio)
        assert result.verdict is SpoofVerdict.SPOOF
        assert result.confidence < 0.5

    def test_run_error_returns_error_verdict(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings()
        check = DeepAntiSpoofCheck(settings)

        mock_processor = MagicMock()
        mock_processor.side_effect = RuntimeError("model failure")

        check._model = MagicMock()
        check._processor = mock_processor

        result = check.run(fake_audio)
        assert result.verdict is SpoofVerdict.ERROR
        assert "model failure" in result.details["error"]
