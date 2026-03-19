"""Anti-spoofing liveness detection via challenge-response.

This module implements a dynamic challenge-response protocol to prove that
the speaker is a live human present at the time of the request — not a
replayed recording, deepfake, or text-to-speech synthesis.

Protocol overview
-----------------
1. **Challenge generation** — the server creates a random phrase (digits or
   words) and packages it into an HMAC-signed, time-limited token.
2. **Client speaks** — the client displays the challenge to the user, who
   reads it aloud while recording.
3. **Verification** — the server receives the audio + token, transcribes
   the audio with OpenAI Whisper, and compares the transcription to the
   expected text embedded in the token.

If the match ratio is above the configured threshold **and** the token has
not expired, the liveness check passes.

Design principles
-----------------
* **Cryptographic token integrity** — challenge tokens are HMAC-SHA256
  signed so clients cannot forge or tamper with the expected text.
* **Time-bounded** — each challenge has a configurable TTL (default 60 s).
  Expired tokens are unconditionally rejected.
* **CSPRNG randomness** — challenges are generated with ``secrets`` to
  prevent prediction.
* **Fuzzy matching** — Whisper may produce minor transcription artifacts,
  so comparison uses ``SequenceMatcher`` with a configurable threshold
  rather than strict equality.
* **Lazy model loading** — same double-checked-locking pattern as the
  biometrics module.

Typical usage::

    from config.settings import LivenessSettings
    from vozid.core.liveness import LivenessVerifier

    verifier = LivenessVerifier(LivenessSettings())

    # 1. Generate a challenge for the client
    challenge = verifier.generate_challenge()
    # → send challenge.display_text + challenge.token to the client

    # 2. Client speaks and sends audio back
    processed = audio_processor.process(raw_bytes)
    result = verifier.verify_challenge(processed, challenge.token)

    print(result.passed, result.match_ratio)  # True, 0.94
"""

from __future__ import annotations

import enum
import hashlib
import hmac
import json
import secrets
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from config.settings import LivenessSettings
    from vozid.core.dsp import ProcessedAudio

from vozid.common.exceptions import LivenessCheckError, TranscriptionError
from vozid.common.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# NATO phonetic alphabet — high-distinctiveness words that Whisper handles
# well across accents.  Kept short to minimise cognitive load on the user.
_NATO_WORDLIST: tuple[str, ...] = (
    "alfa", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
    "hotel", "india", "juliet", "kilo", "lima", "mike", "november",
    "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform",
    "victor", "whiskey", "xray", "yankee", "zulu",
)

# Digit words for DIGIT_SEQUENCE challenges.  Using full words ("zero",
# "one", …) because Whisper reliably transcribes them even for non-native
# speakers.
_DIGIT_WORDS: tuple[str, ...] = (
    "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine",
)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ChallengeType(enum.Enum):
    """Supported challenge generation modes."""

    DIGIT_SEQUENCE = "DIGIT_SEQUENCE"
    WORD_SEQUENCE = "WORD_SEQUENCE"


class LivenessOutcome(enum.Enum):
    """Ternary liveness decision."""

    PASS = "PASS"
    FAIL = "FAIL"
    EXPIRED = "EXPIRED"


# ---------------------------------------------------------------------------
# Public data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Challenge:
    """Immutable challenge issued to the client.

    Attributes:
        display_text: Human-readable text the user must speak aloud.
        expected_normalised: Normalised form used for server-side comparison
            (lowercase, stripped, ASCII-folded).
        token: Opaque HMAC-signed token that the client must return verbatim
            alongside the audio response.  Contains the expected text and
            expiry timestamp, but the client should treat it as opaque.
        challenge_type: The generation mode that was used.
        created_at: Unix timestamp when the challenge was generated.
        expires_at: Unix timestamp after which the token is no longer valid.
    """

    display_text: str
    expected_normalised: str
    token: str
    challenge_type: ChallengeType
    created_at: float
    expires_at: float
    _metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Transcription:
    """Immutable result of Whisper speech-to-text.

    Attributes:
        raw_text: Verbatim text returned by Whisper.
        normalised_text: Cleaned form used for comparison.
        language: Detected (or forced) ISO-639-1 language code.
        sha256_hex: Audio hash for provenance.
    """

    raw_text: str
    normalised_text: str
    language: str
    sha256_hex: str
    _metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LivenessResult:
    """Immutable outcome of a challenge-response liveness check.

    Attributes:
        outcome: ``PASS``, ``FAIL``, or ``EXPIRED``.
        match_ratio: SequenceMatcher ratio [0.0–1.0] between the
            transcription and the expected challenge text.
        threshold: The minimum ratio that was required for PASS.
        transcription: Full transcription details.
        expected_text: The challenge text the user was supposed to speak.
        sha256_hex: Audio hash for provenance.
    """

    outcome: LivenessOutcome
    match_ratio: float
    threshold: float
    transcription: Transcription
    expected_text: str
    sha256_hex: str
    _metadata: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core verifier
# ---------------------------------------------------------------------------


class LivenessVerifier:
    """Whisper-backed challenge-response liveness detector.

    Generates cryptographically signed, time-limited challenges and validates
    user audio responses via speech-to-text comparison.

    The Whisper model is loaded lazily on first transcription.  Call
    :pymeth:`load_model` at start-up if you need fail-fast behaviour.

    Args:
        settings: Frozen liveness configuration.
    """

    _VALID_CHALLENGE_TYPES = frozenset(t.value for t in ChallengeType)

    def __init__(self, settings: LivenessSettings) -> None:
        self._cfg = settings
        self._model: _WhisperModelProtocol | None = None
        self._model_lock = threading.Lock()
        self._validate_settings()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Eagerly load the Whisper model.

        Idempotent — safe to call multiple times.

        Raises:
            TranscriptionError: If the model cannot be loaded.
        """
        self._ensure_model()

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` if the Whisper model is currently in memory."""
        return self._model is not None

    def generate_challenge(self) -> Challenge:
        """Create a new, cryptographically signed challenge.

        Returns:
            A ``Challenge`` containing the display text for the client and
            an opaque signed token.
        """
        challenge_type = ChallengeType(self._cfg.challenge_type)

        if challenge_type is ChallengeType.DIGIT_SEQUENCE:
            display_text = self._generate_digit_sequence()
        else:
            display_text = self._generate_word_sequence()

        expected_normalised = self._normalise_text(display_text)
        now = time.time()
        expires_at = now + self._cfg.challenge_ttl_sec

        token = self._sign_token(expected_normalised, expires_at)

        logger.info(
            "liveness.challenge.generated",
            challenge_type=challenge_type.value,
            display_text=display_text,
            ttl_sec=self._cfg.challenge_ttl_sec,
        )

        return Challenge(
            display_text=display_text,
            expected_normalised=expected_normalised,
            token=token,
            challenge_type=challenge_type,
            created_at=now,
            expires_at=expires_at,
        )

    def transcribe(self, audio: ProcessedAudio) -> Transcription:
        """Transcribe pre-processed audio via Whisper.

        Args:
            audio: Output of ``AudioProcessor.process()``.

        Returns:
            A ``Transcription`` with raw and normalised text.

        Raises:
            TranscriptionError: If Whisper inference fails.
        """
        model = self._ensure_model()

        logger.info(
            "liveness.transcribe.start",
            sha256=audio.sha256_hex,
            duration_sec=round(audio.duration_sec, 3),
        )

        raw_text, language = self._run_whisper(model, audio.signal)
        normalised = self._normalise_text(raw_text)

        logger.info(
            "liveness.transcribe.done",
            sha256=audio.sha256_hex,
            language=language,
            raw_text=raw_text,
            normalised_text=normalised,
        )

        return Transcription(
            raw_text=raw_text,
            normalised_text=normalised,
            language=language,
            sha256_hex=audio.sha256_hex,
        )

    def verify_challenge(
        self,
        audio: ProcessedAudio,
        token: str,
    ) -> LivenessResult:
        """Run the full challenge-response verification.

        Steps:
        1. Decode and verify the HMAC-signed token.
        2. Check the token has not expired.
        3. Transcribe the audio via Whisper.
        4. Compare the transcription to the expected text.
        5. Return PASS / FAIL / EXPIRED.

        Args:
            audio: Output of ``AudioProcessor.process()``.
            token: The opaque token originally returned by
                :pymeth:`generate_challenge`.

        Returns:
            A ``LivenessResult`` with the outcome and match details.

        Raises:
            LivenessCheckError: If the token is malformed or its HMAC is
                invalid (possible tampering).
            TranscriptionError: If Whisper inference fails.
        """
        expected_text, expires_at = self._verify_and_decode_token(token)

        # Check expiry
        if time.time() > expires_at:
            logger.warning(
                "liveness.challenge.expired",
                sha256=audio.sha256_hex,
                expires_at=expires_at,
            )
            # Still transcribe so the caller gets the full audit trail,
            # but force the outcome to EXPIRED.
            transcription = self.transcribe(audio)
            match_ratio = self._compute_match_ratio(
                transcription.normalised_text, expected_text,
            )
            return LivenessResult(
                outcome=LivenessOutcome.EXPIRED,
                match_ratio=match_ratio,
                threshold=self._cfg.min_match_ratio,
                transcription=transcription,
                expected_text=expected_text,
                sha256_hex=audio.sha256_hex,
            )

        transcription = self.transcribe(audio)
        match_ratio = self._compute_match_ratio(
            transcription.normalised_text, expected_text,
        )

        outcome = (
            LivenessOutcome.PASS
            if match_ratio >= self._cfg.min_match_ratio
            else LivenessOutcome.FAIL
        )

        logger.info(
            "liveness.verify",
            outcome=outcome.value,
            match_ratio=round(match_ratio, 4),
            threshold=self._cfg.min_match_ratio,
            expected_text=expected_text,
            transcribed_text=transcription.normalised_text,
            sha256=audio.sha256_hex,
        )

        return LivenessResult(
            outcome=outcome,
            match_ratio=match_ratio,
            threshold=self._cfg.min_match_ratio,
            transcription=transcription,
            expected_text=expected_text,
            sha256_hex=audio.sha256_hex,
        )

    # ------------------------------------------------------------------
    # Challenge generation
    # ------------------------------------------------------------------

    def _generate_digit_sequence(self) -> str:
        """Generate a random sequence of digit words.

        Uses ``secrets.randbelow`` (CSPRNG) for unpredictability.

        Returns:
            Space-separated digit words, e.g. ``"seven three nine one five"``.
        """
        indices = [secrets.randbelow(len(_DIGIT_WORDS)) for _ in range(self._cfg.digit_count)]
        return " ".join(_DIGIT_WORDS[i] for i in indices)

    def _generate_word_sequence(self) -> str:
        """Generate a random sequence of NATO phonetic words.

        Returns:
            Space-separated words, e.g. ``"alfa bravo charlie delta"``.
        """
        indices = [secrets.randbelow(len(_NATO_WORDLIST)) for _ in range(self._cfg.word_count)]
        return " ".join(_NATO_WORDLIST[i] for i in indices)

    # ------------------------------------------------------------------
    # Token signing & verification
    # ------------------------------------------------------------------

    def _sign_token(self, expected_normalised: str, expires_at: float) -> str:
        """Create an HMAC-SHA256 signed, JSON-encoded challenge token.

        Token layout (base-level JSON, then HMAC appended)::

            <base64url(json_payload)>.<hex_hmac>

        The payload contains the expected text and expiry.  The HMAC covers
        the entire payload so the client cannot alter either field.

        Args:
            expected_normalised: The normalised challenge text.
            expires_at: Unix timestamp when the token expires.

        Returns:
            Dot-separated ``<payload>.<signature>`` string.
        """
        import base64

        payload = json.dumps(
            {"text": expected_normalised, "exp": expires_at},
            separators=(",", ":"),
            sort_keys=True,
        ).encode()

        encoded_payload = base64.urlsafe_b64encode(payload).decode()
        signature = self._hmac_hex(encoded_payload)

        return f"{encoded_payload}.{signature}"

    def _verify_and_decode_token(self, token: str) -> tuple[str, float]:
        """Verify the HMAC and decode the challenge token.

        Args:
            token: The ``<payload>.<signature>`` string.

        Returns:
            Tuple of ``(expected_text, expires_at)``.

        Raises:
            LivenessCheckError: If the token is malformed or the HMAC
                does not match (possible tampering).
        """
        import base64

        parts = token.split(".")
        if len(parts) != 2:
            raise LivenessCheckError(
                "Malformed challenge token.",
                detail="Expected format: <payload>.<signature>",
            )

        encoded_payload, provided_signature = parts

        expected_signature = self._hmac_hex(encoded_payload)
        if not hmac.compare_digest(provided_signature, expected_signature):
            raise LivenessCheckError(
                "Invalid challenge token signature — possible tampering.",
            )

        try:
            payload_bytes = base64.urlsafe_b64decode(encoded_payload)
            payload: dict[str, Any] = json.loads(payload_bytes)
            expected_text: str = payload["text"]
            expires_at: float = payload["exp"]
        except (KeyError, json.JSONDecodeError, ValueError) as exc:
            raise LivenessCheckError(
                "Corrupted challenge token payload.",
                detail=str(exc),
            ) from exc

        return expected_text, expires_at

    def _hmac_hex(self, data: str) -> str:
        """Compute HMAC-SHA256 hex digest of a string.

        Args:
            data: The string to sign.

        Returns:
            Lowercase hex digest.
        """
        return hmac.new(
            key=self._cfg.hmac_secret.encode(),
            msg=data.encode(),
            digestmod=hashlib.sha256,
        ).hexdigest()

    # ------------------------------------------------------------------
    # Whisper transcription
    # ------------------------------------------------------------------

    def _ensure_model(self) -> _WhisperModelProtocol:
        """Thread-safe lazy loading with double-checked locking.

        Returns:
            The loaded Whisper model instance.

        Raises:
            TranscriptionError: If loading fails.
        """
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self._model is not None:
                return self._model

            logger.info(
                "liveness.model.loading",
                model_size=self._cfg.whisper_model_size,
                device=self._cfg.whisper_device,
            )

            try:
                import whisper

                model = whisper.load_model(
                    self._cfg.whisper_model_size,
                    device=self._cfg.whisper_device,
                )
            except Exception as exc:
                raise TranscriptionError(
                    f"Failed to load Whisper model '{self._cfg.whisper_model_size}'.",
                    detail=str(exc),
                ) from exc

            self._model = model
            logger.info(
                "liveness.model.loaded",
                model_size=self._cfg.whisper_model_size,
            )
            return self._model

    def _run_whisper(
        self,
        model: _WhisperModelProtocol,
        signal: np.ndarray,
    ) -> tuple[str, str]:
        """Run Whisper inference on a float32 16 kHz waveform.

        Args:
            model: The loaded Whisper model.
            signal: Mono float32 array at 16 kHz.

        Returns:
            Tuple of ``(transcribed_text, detected_language)``.

        Raises:
            TranscriptionError: On any inference failure.
        """
        try:
            decode_options: dict[str, Any] = {"fp16": self._cfg.whisper_fp16}
            if self._cfg.whisper_language is not None:
                decode_options["language"] = self._cfg.whisper_language

            result = model.transcribe(signal, **decode_options)
            text: str = result["text"].strip()
            language: str = result.get("language", "unknown")
        except Exception as exc:
            raise TranscriptionError(
                "Whisper transcription failed.",
                detail=str(exc),
            ) from exc

        return text, language

    # ------------------------------------------------------------------
    # Text comparison
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_text(text: str) -> str:
        """Normalise text for reliable comparison.

        Steps:
        1. Unicode NFKD decomposition + ASCII folding (remove accents).
        2. Lowercase.
        3. Collapse whitespace to single spaces.
        4. Strip leading/trailing whitespace.
        5. Remove common punctuation artifacts Whisper may insert.

        Args:
            text: Raw text from Whisper or challenge generation.

        Returns:
            Cleaned, lowercased, ASCII-only string.
        """
        # NFKD decomposition — separate base characters from diacritics
        decomposed = unicodedata.normalize("NFKD", text)
        # Keep only ASCII characters (strip combining marks / diacritics)
        ascii_only = decomposed.encode("ascii", "ignore").decode()
        # Lowercase + strip punctuation that Whisper may hallucinate
        cleaned = ascii_only.lower()
        cleaned = "".join(c for c in cleaned if c.isalnum() or c.isspace())
        # Collapse whitespace
        return " ".join(cleaned.split())

    @staticmethod
    def _compute_match_ratio(transcription: str, expected: str) -> float:
        """Compute similarity between two normalised strings.

        Uses ``difflib.SequenceMatcher`` which is well-suited for short
        strings and tolerant of minor insertions/deletions that are
        typical of ASR output.

        Args:
            transcription: Normalised Whisper output.
            expected: Normalised challenge text.

        Returns:
            Similarity ratio on [0.0, 1.0].
        """
        if not expected:
            return 0.0
        return SequenceMatcher(None, transcription, expected).ratio()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_settings(self) -> None:
        """Fail fast on invalid configuration."""
        if self._cfg.challenge_type not in self._VALID_CHALLENGE_TYPES:
            raise ValueError(
                f"challenge_type must be one of {self._VALID_CHALLENGE_TYPES}, "
                f"got '{self._cfg.challenge_type}'",
            )

        if self._cfg.hmac_secret == "CHANGE-ME-IN-PRODUCTION":
            logger.warning(
                "liveness.config.insecure_hmac_secret",
                hint="Set VOZID_LIVE_HMAC_SECRET to a strong random value.",
            )


# ---------------------------------------------------------------------------
# Type stub for OpenAI Whisper's model (avoids hard import at module-load
# time while giving IDE guidance).
# ---------------------------------------------------------------------------

class _WhisperModelProtocol:
    """Structural-typing stub for the Whisper model.

    The real class is imported lazily inside ``_ensure_model``.
    """

    def transcribe(
        self,
        audio: np.ndarray,
        **kwargs: Any,
    ) -> dict[str, Any]: ...
