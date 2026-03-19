"""Unit tests for vozid.core.liveness — LivenessVerifier."""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config.settings import LivenessSettings
from vozid.common.exceptions import LivenessCheckError
from vozid.core.liveness import (
    Challenge,
    ChallengeType,
    LivenessOutcome,
    LivenessResult,
    LivenessVerifier,
    Transcription,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def verifier(liveness_settings: LivenessSettings) -> LivenessVerifier:
    return LivenessVerifier(liveness_settings)


def _mock_audio() -> MagicMock:
    """Create a mock ProcessedAudio."""
    audio = MagicMock()
    audio.signal = np.random.default_rng(0).standard_normal(16_000).astype(
        np.float32,
    )
    audio.sha256_hex = "test_audio_hash"
    audio.duration_sec = 1.0
    return audio


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------


class TestTextNormalisation:
    """Tests for the text cleaning utility."""

    def test_lowercase(self) -> None:
        assert LivenessVerifier._normalise_text("HELLO") == "hello"

    def test_strip_punctuation(self) -> None:
        assert LivenessVerifier._normalise_text("hello, world!") == "hello world"

    def test_collapse_whitespace(self) -> None:
        assert LivenessVerifier._normalise_text("  hello   world  ") == "hello world"

    def test_ascii_folding(self) -> None:
        assert LivenessVerifier._normalise_text("café") == "cafe"

    def test_combined_normalisation(self) -> None:
        result = LivenessVerifier._normalise_text("  Héllo,  WORLD!  ")
        assert result == "hello world"

    def test_empty_string(self) -> None:
        assert LivenessVerifier._normalise_text("") == ""


# ---------------------------------------------------------------------------
# Fuzzy match ratio
# ---------------------------------------------------------------------------


class TestMatchRatio:
    """Tests for the SequenceMatcher-based text comparison."""

    def test_identical_strings(self) -> None:
        assert LivenessVerifier._compute_match_ratio("abc", "abc") == 1.0

    def test_completely_different(self) -> None:
        ratio = LivenessVerifier._compute_match_ratio("aaa", "zzz")
        assert ratio == 0.0

    def test_empty_expected_returns_zero(self) -> None:
        assert LivenessVerifier._compute_match_ratio("abc", "") == 0.0

    def test_partial_match(self) -> None:
        ratio = LivenessVerifier._compute_match_ratio(
            "one two three", "one two four",
        )
        assert 0.5 < ratio < 1.0


# ---------------------------------------------------------------------------
# Challenge generation
# ---------------------------------------------------------------------------


class TestChallengeGeneration:
    """Tests for challenge phrase creation."""

    def test_digit_challenge_has_correct_word_count(self) -> None:
        settings = LivenessSettings(
            hmac_secret="test",
            challenge_type="DIGIT_SEQUENCE",
            digit_count=5,
        )
        verifier = LivenessVerifier(settings)
        challenge = verifier.generate_challenge()
        assert isinstance(challenge, Challenge)
        assert challenge.challenge_type is ChallengeType.DIGIT_SEQUENCE
        assert len(challenge.display_text.split()) == 5

    def test_word_challenge_has_correct_word_count(self) -> None:
        settings = LivenessSettings(
            hmac_secret="test",
            challenge_type="WORD_SEQUENCE",
            word_count=4,
        )
        verifier = LivenessVerifier(settings)
        challenge = verifier.generate_challenge()
        assert challenge.challenge_type is ChallengeType.WORD_SEQUENCE
        assert len(challenge.display_text.split()) == 4

    def test_challenge_contains_token(self, verifier: LivenessVerifier) -> None:
        challenge = verifier.generate_challenge()
        assert isinstance(challenge.token, str)
        assert "." in challenge.token  # <payload>.<signature>

    def test_challenge_has_valid_timestamps(self, verifier: LivenessVerifier) -> None:
        before = time.time()
        challenge = verifier.generate_challenge()
        after = time.time()
        assert challenge.created_at >= before
        assert challenge.created_at <= after
        assert challenge.expires_at > challenge.created_at

    def test_challenges_are_unique(self, verifier: LivenessVerifier) -> None:
        c1 = verifier.generate_challenge()
        c2 = verifier.generate_challenge()
        assert c1.token != c2.token

    def test_expected_normalised_matches_display(
        self, verifier: LivenessVerifier,
    ) -> None:
        challenge = verifier.generate_challenge()
        expected = LivenessVerifier._normalise_text(challenge.display_text)
        assert challenge.expected_normalised == expected


# ---------------------------------------------------------------------------
# Token signing & verification
# ---------------------------------------------------------------------------


class TestTokenIntegrity:
    """Tests for HMAC token signing and verification."""

    def test_valid_token_decodes(self, verifier: LivenessVerifier) -> None:
        challenge = verifier.generate_challenge()
        text, exp = verifier._verify_and_decode_token(challenge.token)
        assert text == challenge.expected_normalised
        assert exp == challenge.expires_at

    def test_tampered_payload_raises(self, verifier: LivenessVerifier) -> None:
        challenge = verifier.generate_challenge()
        parts = challenge.token.split(".")
        tampered_token = f"{parts[0]}x.{parts[1]}"
        with pytest.raises(LivenessCheckError, match="[Ii]nvalid.*signature"):
            verifier._verify_and_decode_token(tampered_token)

    def test_tampered_signature_raises(self, verifier: LivenessVerifier) -> None:
        challenge = verifier.generate_challenge()
        parts = challenge.token.split(".")
        tampered_token = f"{parts[0]}.{'0' * 64}"
        with pytest.raises(LivenessCheckError, match="[Ii]nvalid.*signature"):
            verifier._verify_and_decode_token(tampered_token)

    def test_malformed_token_raises(self, verifier: LivenessVerifier) -> None:
        with pytest.raises(LivenessCheckError, match="[Mm]alformed"):
            verifier._verify_and_decode_token("no-dot-separator")

    def test_different_secret_cannot_verify(self) -> None:
        v1 = LivenessVerifier(LivenessSettings(hmac_secret="secret-A"))
        v2 = LivenessVerifier(LivenessSettings(hmac_secret="secret-B"))
        challenge = v1.generate_challenge()
        with pytest.raises(LivenessCheckError):
            v2._verify_and_decode_token(challenge.token)


# ---------------------------------------------------------------------------
# Full challenge-response verification
# ---------------------------------------------------------------------------


class TestVerifyChallenge:
    """Tests for the end-to-end verify_challenge flow (mocked Whisper)."""

    def test_pass_when_transcription_matches(
        self, verifier: LivenessVerifier,
    ) -> None:
        challenge = verifier.generate_challenge()
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": challenge.display_text,
            "language": "en",
        }
        verifier._model = mock_model

        result = verifier.verify_challenge(_mock_audio(), challenge.token)
        assert result.outcome is LivenessOutcome.PASS
        assert result.match_ratio >= 0.85

    def test_fail_when_transcription_wrong(
        self, verifier: LivenessVerifier,
    ) -> None:
        challenge = verifier.generate_challenge()
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": "completely wrong text nothing matches at all here",
            "language": "en",
        }
        verifier._model = mock_model

        result = verifier.verify_challenge(_mock_audio(), challenge.token)
        assert result.outcome is LivenessOutcome.FAIL
        assert result.match_ratio < 0.85

    def test_expired_token_outcome(self) -> None:
        settings = LivenessSettings(hmac_secret="test", challenge_ttl_sec=10)
        verifier = LivenessVerifier(settings)
        challenge = verifier.generate_challenge()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": challenge.display_text,
            "language": "en",
        }
        verifier._model = mock_model

        # Fast-forward time past the expiry
        with patch("vozid.core.liveness.time") as mock_time:
            mock_time.time.return_value = challenge.expires_at + 1
            result = verifier.verify_challenge(_mock_audio(), challenge.token)

        assert result.outcome is LivenessOutcome.EXPIRED

    def test_result_contains_transcription_details(
        self, verifier: LivenessVerifier,
    ) -> None:
        challenge = verifier.generate_challenge()
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": "some spoken text",
            "language": "pt",
        }
        verifier._model = mock_model

        result = verifier.verify_challenge(_mock_audio(), challenge.token)
        assert isinstance(result, LivenessResult)
        assert isinstance(result.transcription, Transcription)
        assert result.transcription.language == "pt"
        assert result.sha256_hex == "test_audio_hash"
        assert result.expected_text == challenge.expected_normalised
        assert result.threshold == verifier._cfg.min_match_ratio

    def test_result_has_correct_sha256(
        self, verifier: LivenessVerifier,
    ) -> None:
        challenge = verifier.generate_challenge()
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "x", "language": "en"}
        verifier._model = mock_model

        audio = _mock_audio()
        audio.sha256_hex = "specific_hash_value"
        result = verifier.verify_challenge(audio, challenge.token)
        assert result.sha256_hex == "specific_hash_value"


# ---------------------------------------------------------------------------
# Model loading state
# ---------------------------------------------------------------------------


class TestIsLoaded:
    """Tests for the is_loaded property."""

    def test_not_loaded_initially(self, verifier: LivenessVerifier) -> None:
        assert verifier.is_loaded is False

    def test_loaded_after_model_set(self, verifier: LivenessVerifier) -> None:
        verifier._model = MagicMock()
        assert verifier.is_loaded is True


# ---------------------------------------------------------------------------
# Settings validation
# ---------------------------------------------------------------------------


class TestSettingsValidation:
    """Tests for configuration constraints."""

    def test_invalid_challenge_type_raises(self) -> None:
        with pytest.raises(ValueError, match="challenge_type"):
            LivenessVerifier(
                LivenessSettings(hmac_secret="test", challenge_type="INVALID_TYPE"),
            )


# ---------------------------------------------------------------------------
# Challenge vocabulary guards
# ---------------------------------------------------------------------------


class TestChallengeVocabulary:
    """Guard: verify challenge words are drawn from the correct word lists.

    If the vocabulary lists were accidentally emptied or mutated, or if
    the random selection used the wrong list, these tests catch it.
    """

    _DIGIT_WORDS = frozenset({
        "zero", "one", "two", "three", "four",
        "five", "six", "seven", "eight", "nine",
    })

    _NATO_WORDS = frozenset({
        "alfa", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
        "hotel", "india", "juliet", "kilo", "lima", "mike", "november",
        "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform",
        "victor", "whiskey", "xray", "yankee", "zulu",
    })

    def test_digit_challenge_uses_only_digit_words(self) -> None:
        settings = LivenessSettings(
            hmac_secret="test", challenge_type="DIGIT_SEQUENCE", digit_count=10,
        )
        verifier = LivenessVerifier(settings)
        for _ in range(5):
            challenge = verifier.generate_challenge()
            for word in challenge.display_text.split():
                assert word in self._DIGIT_WORDS, (
                    f"'{word}' is not a valid digit word"
                )

    def test_word_challenge_uses_only_nato_words(self) -> None:
        settings = LivenessSettings(
            hmac_secret="test", challenge_type="WORD_SEQUENCE", word_count=8,
        )
        verifier = LivenessVerifier(settings)
        for _ in range(5):
            challenge = verifier.generate_challenge()
            for word in challenge.display_text.split():
                assert word in self._NATO_WORDS, (
                    f"'{word}' is not in the NATO alphabet"
                )


# ---------------------------------------------------------------------------
# Token payload inspection
# ---------------------------------------------------------------------------


class TestTokenPayloadContents:
    """Verify the HMAC token actually encodes the correct data.

    These tests decode the token internals to ensure the payload contains
    the right text and expiry — not just that signing/verification works.
    """

    def test_token_payload_contains_correct_text(
        self, verifier: LivenessVerifier,
    ) -> None:
        import base64
        import json as _json

        challenge = verifier.generate_challenge()
        payload_b64, _sig = challenge.token.split(".")
        payload = _json.loads(base64.urlsafe_b64decode(payload_b64))

        assert payload["text"] == challenge.expected_normalised
        assert payload["exp"] == challenge.expires_at

    def test_token_payload_text_matches_normalised_display(
        self, verifier: LivenessVerifier,
    ) -> None:
        """The text in the token must be the normalised form of display_text."""
        challenge = verifier.generate_challenge()
        normalised = LivenessVerifier._normalise_text(challenge.display_text)
        text_from_token, _ = verifier._verify_and_decode_token(challenge.token)
        assert text_from_token == normalised

    def test_hmac_changes_when_secret_changes(self) -> None:
        """Guard: HMAC must depend on the secret — otherwise tokens are forgeable."""
        v1 = LivenessVerifier(LivenessSettings(hmac_secret="secret-A"))
        v2 = LivenessVerifier(LivenessSettings(hmac_secret="secret-B"))
        c1 = v1.generate_challenge()
        c2 = v2.generate_challenge()
        # Even if challenges had the same text, the HMAC signatures differ
        sig1 = c1.token.split(".")[1]
        sig2 = c2.token.split(".")[1]
        assert sig1 != sig2
