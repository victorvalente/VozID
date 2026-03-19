"""Integration tests — liveness challenge-response flow.

These tests exercise the complete liveness pipeline with real HMAC token
signing, real text normalisation, and real fuzzy matching.  Only the
Whisper model is faked to return configurable transcriptions.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from vozid.core.dsp import AudioProcessor
from vozid.core.liveness import (
    ChallengeType,
    LivenessOutcome,
    LivenessVerifier,
)

# The _FakeWhisper from conftest is injected via the `fake_whisper` fixture.


# ---------------------------------------------------------------------------
# Happy path: challenge → speak correctly → PASS
# ---------------------------------------------------------------------------


class TestLivenessPass:
    """End-to-end liveness flow where the user speaks the correct phrase."""

    def test_correct_transcription_passes(
        self,
        audio_processor: AudioProcessor,
        liveness_verifier: LivenessVerifier,
        fake_whisper,
        enrollment_wav: bytes,
    ) -> None:
        # 1. Generate challenge
        challenge = liveness_verifier.generate_challenge()
        assert challenge.challenge_type is ChallengeType.DIGIT_SEQUENCE

        # 2. Simulate the user speaking the exact challenge text
        fake_whisper.next_transcription = challenge.display_text

        # 3. Process the audio and verify
        processed = audio_processor.process(enrollment_wav)
        result = liveness_verifier.verify_challenge(processed, challenge.token)

        assert result.outcome is LivenessOutcome.PASS
        assert result.match_ratio >= 0.85
        assert result.expected_text == challenge.expected_normalised
        assert result.sha256_hex == processed.sha256_hex

    def test_minor_whisper_artefacts_still_pass(
        self,
        audio_processor: AudioProcessor,
        liveness_verifier: LivenessVerifier,
        fake_whisper,
        enrollment_wav: bytes,
    ) -> None:
        """Whisper may add punctuation or capitalise — fuzzy match handles it."""
        challenge = liveness_verifier.generate_challenge()

        # Simulate Whisper adding punctuation and capitalisation
        fake_whisper.next_transcription = challenge.display_text.upper() + "."

        processed = audio_processor.process(enrollment_wav)
        result = liveness_verifier.verify_challenge(processed, challenge.token)

        # Text normalisation strips punctuation and lowercases → still matches
        assert result.outcome is LivenessOutcome.PASS


# ---------------------------------------------------------------------------
# Failure path: wrong transcription → FAIL
# ---------------------------------------------------------------------------


class TestLivenessFail:
    """End-to-end liveness flow where the user speaks the wrong phrase."""

    def test_completely_wrong_transcription_fails(
        self,
        audio_processor: AudioProcessor,
        liveness_verifier: LivenessVerifier,
        fake_whisper,
        enrollment_wav: bytes,
    ) -> None:
        challenge = liveness_verifier.generate_challenge()
        fake_whisper.next_transcription = "something completely unrelated and wrong"

        processed = audio_processor.process(enrollment_wav)
        result = liveness_verifier.verify_challenge(processed, challenge.token)

        assert result.outcome is LivenessOutcome.FAIL
        assert result.match_ratio < 0.85

    def test_empty_transcription_fails(
        self,
        audio_processor: AudioProcessor,
        liveness_verifier: LivenessVerifier,
        fake_whisper,
        enrollment_wav: bytes,
    ) -> None:
        challenge = liveness_verifier.generate_challenge()
        fake_whisper.next_transcription = ""

        processed = audio_processor.process(enrollment_wav)
        result = liveness_verifier.verify_challenge(processed, challenge.token)

        assert result.outcome is LivenessOutcome.FAIL
        assert result.match_ratio == 0.0


# ---------------------------------------------------------------------------
# Expiry path: token has expired → EXPIRED
# ---------------------------------------------------------------------------


class TestLivenessExpired:
    """End-to-end liveness flow where the challenge token has expired."""

    def test_expired_token_returns_expired_outcome(
        self,
        audio_processor: AudioProcessor,
        liveness_verifier: LivenessVerifier,
        fake_whisper,
        enrollment_wav: bytes,
    ) -> None:
        challenge = liveness_verifier.generate_challenge()

        # Even with correct transcription, an expired token is EXPIRED
        fake_whisper.next_transcription = challenge.display_text

        processed = audio_processor.process(enrollment_wav)

        with patch("vozid.core.liveness.time") as mock_time:
            mock_time.time.return_value = challenge.expires_at + 1
            result = liveness_verifier.verify_challenge(processed, challenge.token)

        assert result.outcome is LivenessOutcome.EXPIRED


# ---------------------------------------------------------------------------
# Token integrity
# ---------------------------------------------------------------------------


class TestTokenIntegrity:
    """Verify that real HMAC tokens survive the full roundtrip."""

    def test_token_survives_challenge_response_roundtrip(
        self,
        liveness_verifier: LivenessVerifier,
    ) -> None:
        challenge = liveness_verifier.generate_challenge()

        # The token should be decodable with the same verifier
        text, exp = liveness_verifier._verify_and_decode_token(challenge.token)
        assert text == challenge.expected_normalised
        assert exp == challenge.expires_at

    def test_multiple_challenges_have_different_tokens(
        self,
        liveness_verifier: LivenessVerifier,
    ) -> None:
        c1 = liveness_verifier.generate_challenge()
        c2 = liveness_verifier.generate_challenge()
        assert c1.token != c2.token
        # But both are valid
        liveness_verifier._verify_and_decode_token(c1.token)
        liveness_verifier._verify_and_decode_token(c2.token)

    def test_result_transcription_flows_through(
        self,
        audio_processor: AudioProcessor,
        liveness_verifier: LivenessVerifier,
        fake_whisper,
        enrollment_wav: bytes,
    ) -> None:
        """Verify that the Whisper output is correctly captured in the result."""
        challenge = liveness_verifier.generate_challenge()
        fake_whisper.next_transcription = "test transcription output"
        fake_whisper.next_language = "pt"

        processed = audio_processor.process(enrollment_wav)
        result = liveness_verifier.verify_challenge(processed, challenge.token)

        assert result.transcription.raw_text == "test transcription output"
        assert result.transcription.language == "pt"
        assert result.transcription.sha256_hex == processed.sha256_hex
