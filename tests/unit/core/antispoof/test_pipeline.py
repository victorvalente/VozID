"""Tests for the AntiSpoofPipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import numpy as np
import pytest

from config.settings import AntiSpoofSettings
from vozid.core.antispoof._protocols import AntiSpoofCheck, ChallengeResponseAntiSpoofCheck
from vozid.core.antispoof._types import CheckResult, SpoofVerdict, TierName
from vozid.core.antispoof.pipeline import AntiSpoofPipeline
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
        sha256_hex="fakehash",
    )


class _FakeCheck(AntiSpoofCheck):
    """Configurable fake check for testing."""

    def __init__(
        self,
        name: str,
        tier: TierName,
        verdict: SpoofVerdict,
        confidence: float = 0.9,
    ) -> None:
        self._name = name
        self._tier = tier
        self._verdict = verdict
        self._confidence = confidence

    @property
    def check_name(self) -> str:
        return self._name

    @property
    def tier(self) -> TierName:
        return self._tier

    def run(self, audio: ProcessedAudio) -> CheckResult:
        return CheckResult(
            check_name=self._name,
            tier=self._tier,
            verdict=self._verdict,
            confidence=self._confidence,
            latency_ms=1.0,
        )


class _FakeChallengeCheck(ChallengeResponseAntiSpoofCheck):
    def __init__(self, verdict: SpoofVerdict) -> None:
        self._verdict = verdict

    @property
    def check_name(self) -> str:
        return "fake_challenge"

    def run_with_token(self, audio: ProcessedAudio, token: str) -> CheckResult:
        return CheckResult(
            check_name=self.check_name,
            tier=self.tier,
            verdict=self._verdict,
            confidence=0.95,
            latency_ms=2.0,
        )


class TestPipelineOrchestration:
    """Pipeline runs checks in order and short-circuits on SPOOF."""

    def test_all_genuine(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_enabled=True, tier2_neural_enabled=True)
        tier1 = _FakeCheck("t1", TierName.TIER1_SPECTRAL, SpoofVerdict.GENUINE)
        tier2 = _FakeCheck("t2", TierName.TIER2_NEURAL, SpoofVerdict.GENUINE)

        pipeline = AntiSpoofPipeline(settings, tier1_checks=(tier1,), tier2_checks=(tier2,))
        result = pipeline.run_sync(fake_audio)

        assert result.verdict is SpoofVerdict.GENUINE
        assert len(result.tier_results) == 2

    def test_tier1_spoof_short_circuits(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_enabled=True, tier2_neural_enabled=True)
        tier1 = _FakeCheck("t1", TierName.TIER1_SPECTRAL, SpoofVerdict.SPOOF)
        tier2 = _FakeCheck("t2", TierName.TIER2_NEURAL, SpoofVerdict.GENUINE)

        pipeline = AntiSpoofPipeline(settings, tier1_checks=(tier1,), tier2_checks=(tier2,))
        result = pipeline.run_sync(fake_audio)

        assert result.verdict is SpoofVerdict.SPOOF
        assert len(result.tier_results) == 1  # Tier 2 was skipped

    def test_tier2_spoof(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_enabled=True, tier2_neural_enabled=True)
        tier1 = _FakeCheck("t1", TierName.TIER1_SPECTRAL, SpoofVerdict.GENUINE)
        tier2 = _FakeCheck("t2", TierName.TIER2_NEURAL, SpoofVerdict.SPOOF)

        pipeline = AntiSpoofPipeline(settings, tier1_checks=(tier1,), tier2_checks=(tier2,))
        result = pipeline.run_sync(fake_audio)

        assert result.verdict is SpoofVerdict.SPOOF
        assert len(result.tier_results) == 2

    def test_tier1_disabled_skips(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_enabled=False, tier2_neural_enabled=True)
        tier1 = _FakeCheck("t1", TierName.TIER1_SPECTRAL, SpoofVerdict.SPOOF)
        tier2 = _FakeCheck("t2", TierName.TIER2_NEURAL, SpoofVerdict.GENUINE)

        pipeline = AntiSpoofPipeline(settings, tier1_checks=(tier1,), tier2_checks=(tier2,))
        result = pipeline.run_sync(fake_audio)

        assert result.verdict is SpoofVerdict.GENUINE
        assert len(result.tier_results) == 1  # Only Tier 2

    def test_both_disabled_returns_skipped(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_enabled=False, tier2_neural_enabled=False)
        pipeline = AntiSpoofPipeline(settings)
        result = pipeline.run_sync(fake_audio)

        assert result.verdict is SpoofVerdict.SKIPPED
        assert len(result.tier_results) == 0


class TestPipelineChallengeResponse:
    """Pipeline handles challenge-response checks correctly."""

    def test_challenge_with_token(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier2_challenge_enabled=True)
        challenge = _FakeChallengeCheck(SpoofVerdict.GENUINE)

        pipeline = AntiSpoofPipeline(settings, tier2_checks=(challenge,))
        result = pipeline.run_sync(fake_audio, liveness_token="test-token")

        assert result.verdict is SpoofVerdict.GENUINE
        assert len(result.tier_results) == 1
        assert result.tier_results[0].checks[0].check_name == "fake_challenge"

    def test_challenge_without_token_skips(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier2_challenge_enabled=True)
        challenge = _FakeChallengeCheck(SpoofVerdict.GENUINE)

        pipeline = AntiSpoofPipeline(settings, tier2_checks=(challenge,))
        result = pipeline.run_sync(fake_audio, liveness_token=None)

        # Challenge check runs as normal AntiSpoofCheck.run() → SKIPPED
        assert result.tier_results[0].checks[0].verdict is SpoofVerdict.SKIPPED


class TestPipelineVerdictAggregation:
    """Pipeline aggregates verdicts correctly."""

    def test_inconclusive_propagates(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_enabled=True, tier2_neural_enabled=True)
        tier1 = _FakeCheck("t1", TierName.TIER1_SPECTRAL, SpoofVerdict.GENUINE)
        tier2 = _FakeCheck("t2", TierName.TIER2_NEURAL, SpoofVerdict.INCONCLUSIVE)

        pipeline = AntiSpoofPipeline(settings, tier1_checks=(tier1,), tier2_checks=(tier2,))
        result = pipeline.run_sync(fake_audio)

        assert result.verdict is SpoofVerdict.INCONCLUSIVE

    def test_error_propagates(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings(tier1_enabled=True)
        tier1 = _FakeCheck("t1", TierName.TIER1_SPECTRAL, SpoofVerdict.ERROR)

        pipeline = AntiSpoofPipeline(settings, tier1_checks=(tier1,))
        result = pipeline.run_sync(fake_audio)

        assert result.verdict is SpoofVerdict.ERROR

    def test_profile_in_result(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings()
        pipeline = AntiSpoofPipeline(settings)
        result = pipeline.run_sync(fake_audio, profile="B")

        assert result.profile == "B"

    def test_sha256_in_result(self, fake_audio: ProcessedAudio) -> None:
        settings = AntiSpoofSettings()
        pipeline = AntiSpoofPipeline(settings)
        result = pipeline.run_sync(fake_audio)

        assert result.sha256_hex == "fakehash"
