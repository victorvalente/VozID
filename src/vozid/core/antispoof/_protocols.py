"""Abstract base classes for anti-spoofing checks."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

from vozid.core.antispoof._types import CheckResult, SpoofVerdict, TierName

if TYPE_CHECKING:
    from vozid.core.dsp import ProcessedAudio


class AntiSpoofCheck(abc.ABC):
    """Base class for synchronous anti-spoofing checks."""

    @property
    @abc.abstractmethod
    def check_name(self) -> str:
        """Human-readable name of this check."""

    @property
    def tier(self) -> TierName:
        """The tier this check belongs to. Override in subclasses."""
        return TierName.TIER1_SPECTRAL

    @abc.abstractmethod
    def run(self, audio: ProcessedAudio) -> CheckResult:
        """Execute the check against pre-processed audio."""

    def load_model(self) -> None:
        """Eagerly load any models needed. No-op by default."""

    @property
    def is_loaded(self) -> bool:
        """Return True if the check is ready to run. True by default."""
        return True


class AsyncAntiSpoofCheck(abc.ABC):
    """Base class for asynchronous (background) anti-spoofing checks."""

    @property
    @abc.abstractmethod
    def check_name(self) -> str:
        """Human-readable name of this check."""

    @property
    def tier(self) -> TierName:
        """The tier this check belongs to."""
        return TierName.TIER3_FORENSIC

    @abc.abstractmethod
    async def run_async(self, audio: ProcessedAudio) -> CheckResult:
        """Execute the check asynchronously."""


class ChallengeResponseAntiSpoofCheck(AntiSpoofCheck):
    """Anti-spoofing check that requires a liveness challenge token.

    The base ``run()`` method returns SKIPPED (no token available).
    Use ``run_with_token()`` when a liveness token is present.
    """

    @property
    def tier(self) -> TierName:
        return TierName.TIER2_CHALLENGE

    def run(self, audio: ProcessedAudio) -> CheckResult:
        """Return SKIPPED — no token available for a standalone run."""
        return CheckResult(
            check_name=self.check_name,
            tier=self.tier,
            verdict=SpoofVerdict.SKIPPED,
            confidence=0.0,
            latency_ms=0.0,
            details={"reason": "no_liveness_token"},
        )

    @abc.abstractmethod
    def run_with_token(self, audio: ProcessedAudio, token: str) -> CheckResult:
        """Execute the check using the liveness challenge token."""
