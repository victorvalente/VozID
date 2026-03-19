"""Tier 2: Challenge-response adapter wrapping the existing LivenessVerifier.

Translates ``LivenessResult`` outcomes into the anti-spoofing
``CheckResult`` data model.  Shares the **same** ``LivenessVerifier``
instance (single Whisper model).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from vozid.common.logging import get_logger
from vozid.core.antispoof._protocols import ChallengeResponseAntiSpoofCheck
from vozid.core.antispoof._types import CheckResult, SpoofVerdict, TierName

if TYPE_CHECKING:
    from vozid.core.dsp import ProcessedAudio
    from vozid.core.liveness import LivenessVerifier

logger = get_logger(__name__)


class ChallengeResponseCheck(ChallengeResponseAntiSpoofCheck):
    """Adapter that wraps LivenessVerifier as an anti-spoofing check.

    Maps liveness outcomes to spoof verdicts:
    - PASS → GENUINE
    - FAIL → SPOOF
    - EXPIRED → INCONCLUSIVE
    """

    def __init__(self, liveness_verifier: LivenessVerifier) -> None:
        self._verifier = liveness_verifier

    @property
    def check_name(self) -> str:
        return "challenge_response"

    def run_with_token(self, audio: ProcessedAudio, token: str) -> CheckResult:
        """Verify the challenge token and translate the outcome."""
        from vozid.core.liveness import LivenessOutcome

        start = time.perf_counter()

        try:
            result = self._verifier.verify_challenge(audio, token)

            verdict_map = {
                LivenessOutcome.PASS: SpoofVerdict.GENUINE,
                LivenessOutcome.FAIL: SpoofVerdict.SPOOF,
                LivenessOutcome.EXPIRED: SpoofVerdict.INCONCLUSIVE,
            }

            verdict = verdict_map[result.outcome]
            confidence = result.match_ratio

            return CheckResult(
                check_name=self.check_name,
                tier=self.tier,
                verdict=verdict,
                confidence=confidence,
                latency_ms=(time.perf_counter() - start) * 1000,
                details={
                    "liveness_outcome": result.outcome.value,
                    "match_ratio": round(result.match_ratio, 4),
                    "threshold": result.threshold,
                },
            )

        except Exception as exc:
            logger.warning("antispoof.tier2_challenge.error", error=str(exc))
            return CheckResult(
                check_name=self.check_name,
                tier=self.tier,
                verdict=SpoofVerdict.ERROR,
                confidence=0.0,
                latency_ms=(time.perf_counter() - start) * 1000,
                details={"error": str(exc)},
            )
