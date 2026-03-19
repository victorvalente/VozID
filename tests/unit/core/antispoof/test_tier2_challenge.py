"""Tests for Tier 2 challenge-response adapter."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import numpy as np
import pytest

from vozid.core.antispoof._types import SpoofVerdict, TierName
from vozid.core.antispoof.tier2_challenge import ChallengeResponseCheck
from vozid.core.dsp import ProcessedAudio
from vozid.core.liveness import LivenessOutcome, LivenessResult, Transcription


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


def _make_liveness_result(outcome: LivenessOutcome, match_ratio: float = 0.95) -> LivenessResult:
    return LivenessResult(
        outcome=outcome,
        match_ratio=match_ratio,
        threshold=0.85,
        transcription=Transcription(
            raw_text="one two three",
            normalised_text="one two three",
            language="en",
            sha256_hex="abc123",
        ),
        expected_text="one two three",
        sha256_hex="abc123",
    )


class TestChallengeResponseCheck:
    def test_check_name(self) -> None:
        mock_verifier = MagicMock()
        check = ChallengeResponseCheck(mock_verifier)
        assert check.check_name == "challenge_response"

    def test_tier(self) -> None:
        mock_verifier = MagicMock()
        check = ChallengeResponseCheck(mock_verifier)
        assert check.tier is TierName.TIER2_CHALLENGE

    def test_run_without_token_returns_skipped(self, fake_audio: ProcessedAudio) -> None:
        mock_verifier = MagicMock()
        check = ChallengeResponseCheck(mock_verifier)
        result = check.run(fake_audio)
        assert result.verdict is SpoofVerdict.SKIPPED
        assert result.details["reason"] == "no_liveness_token"

    def test_pass_maps_to_genuine(self, fake_audio: ProcessedAudio) -> None:
        mock_verifier = MagicMock()
        mock_verifier.verify_challenge.return_value = _make_liveness_result(
            LivenessOutcome.PASS, 0.95,
        )
        check = ChallengeResponseCheck(mock_verifier)
        result = check.run_with_token(fake_audio, "test-token")

        assert result.verdict is SpoofVerdict.GENUINE
        assert result.confidence == 0.95
        assert result.details["liveness_outcome"] == "PASS"

    def test_fail_maps_to_spoof(self, fake_audio: ProcessedAudio) -> None:
        mock_verifier = MagicMock()
        mock_verifier.verify_challenge.return_value = _make_liveness_result(
            LivenessOutcome.FAIL, 0.3,
        )
        check = ChallengeResponseCheck(mock_verifier)
        result = check.run_with_token(fake_audio, "test-token")

        assert result.verdict is SpoofVerdict.SPOOF
        assert result.confidence == 0.3

    def test_expired_maps_to_inconclusive(self, fake_audio: ProcessedAudio) -> None:
        mock_verifier = MagicMock()
        mock_verifier.verify_challenge.return_value = _make_liveness_result(
            LivenessOutcome.EXPIRED, 0.9,
        )
        check = ChallengeResponseCheck(mock_verifier)
        result = check.run_with_token(fake_audio, "test-token")

        assert result.verdict is SpoofVerdict.INCONCLUSIVE

    def test_exception_returns_error(self, fake_audio: ProcessedAudio) -> None:
        mock_verifier = MagicMock()
        mock_verifier.verify_challenge.side_effect = RuntimeError("boom")
        check = ChallengeResponseCheck(mock_verifier)
        result = check.run_with_token(fake_audio, "test-token")

        assert result.verdict is SpoofVerdict.ERROR
        assert "boom" in result.details["error"]
