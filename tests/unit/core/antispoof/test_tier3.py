"""Tests for Tier 3 forensic anti-spoofing scanner."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from vozid.core.antispoof._types import SpoofVerdict, TierName
from vozid.core.antispoof.tier3_forensic import ForensicScanner
from vozid.core.dsp import ProcessedAudio


@pytest.fixture()
def fake_audio() -> ProcessedAudio:
    rng = np.random.default_rng(42)
    signal = rng.standard_normal(32000).astype(np.float32)
    mel = np.zeros((80, 200), dtype=np.float32)
    return ProcessedAudio(
        signal=signal,
        sample_rate=16000,
        mel_spectrogram=mel,
        speech_ratio=0.9,
        duration_sec=2.0,
        sha256_hex="abc123",
    )


class TestForensicScanner:
    def test_check_name(self) -> None:
        scanner = ForensicScanner()
        assert scanner.check_name == "forensic_scanner"

    def test_tier(self) -> None:
        scanner = ForensicScanner()
        assert scanner.tier is TierName.TIER3_FORENSIC

    @pytest.mark.asyncio
    async def test_run_async_returns_result(self, fake_audio: ProcessedAudio) -> None:
        scanner = ForensicScanner()
        result = await scanner.run_async(fake_audio)

        assert result.check_name == "forensic_scanner"
        assert result.tier is TierName.TIER3_FORENSIC
        assert result.verdict in set(SpoofVerdict)
        assert result.latency_ms > 0
        assert "anomalies" in result.details

    @pytest.mark.asyncio
    async def test_run_async_genuine_audio(self, fake_audio: ProcessedAudio) -> None:
        """Natural-sounding audio should get reasonable forensic analysis."""
        scanner = ForensicScanner()
        result = await scanner.run_async(fake_audio)

        # Result should have analysis details regardless of verdict
        assert "double_compression_score" in result.details
        assert "jitter_score" in result.details
        assert "spectral_consistency" in result.details

    def test_analyse_directly(self, fake_audio: ProcessedAudio) -> None:
        """Test the synchronous _analyse method directly."""
        scanner = ForensicScanner()
        result = scanner._analyse(fake_audio)

        assert result.check_name == "forensic_scanner"
        assert 0.0 <= result.confidence <= 1.0

    def test_short_signal(self) -> None:
        """Very short signals should not crash."""
        signal = np.zeros(100, dtype=np.float32)
        mel = np.zeros((80, 1), dtype=np.float32)
        short_audio = ProcessedAudio(
            signal=signal,
            sample_rate=16000,
            mel_spectrogram=mel,
            speech_ratio=1.0,
            duration_sec=0.00625,
            sha256_hex="short",
        )
        scanner = ForensicScanner()
        result = scanner._analyse(short_audio)
        assert result.verdict in set(SpoofVerdict)

    def test_silent_signal(self) -> None:
        """All-zeros signal should not crash."""
        signal = np.zeros(16000, dtype=np.float32)
        mel = np.zeros((80, 100), dtype=np.float32)
        silent_audio = ProcessedAudio(
            signal=signal,
            sample_rate=16000,
            mel_spectrogram=mel,
            speech_ratio=0.0,
            duration_sec=1.0,
            sha256_hex="silent",
        )
        scanner = ForensicScanner()
        result = scanner._analyse(silent_audio)
        assert result.verdict in set(SpoofVerdict)
