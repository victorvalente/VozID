"""Anti-spoofing pipeline orchestrator.

Runs anti-spoofing checks in tiered order with short-circuit logic:
Tier 1 → (if SPOOF, stop) → Tier 2 → (if SPOOF, stop) → aggregate.
Tier 3 is dispatched asynchronously (fire-and-forget).
"""

from __future__ import annotations

import time
import uuid
from typing import TYPE_CHECKING

from vozid.common.logging import get_logger
from vozid.core.antispoof._protocols import (
    AntiSpoofCheck,
    AsyncAntiSpoofCheck,
    ChallengeResponseAntiSpoofCheck,
)
from vozid.core.antispoof._types import (
    PipelineResult,
    SpoofVerdict,
    TierName,
    TierResult,
    aggregate_verdicts,
)

if TYPE_CHECKING:
    from config.settings import AntiSpoofSettings
    from vozid.core.dsp import ProcessedAudio

logger = get_logger(__name__)


class AntiSpoofPipeline:
    """Tiered anti-spoofing pipeline with short-circuit logic.

    Args:
        settings: Anti-spoofing configuration.
        tier1_checks: Tuple of Tier 1 checks to run.
        tier2_checks: Tuple of Tier 2 checks to run.
        tier3_checks: Tuple of Tier 3 async checks.
    """

    def __init__(
        self,
        settings: AntiSpoofSettings,
        tier1_checks: tuple[AntiSpoofCheck, ...] = (),
        tier2_checks: tuple[AntiSpoofCheck | ChallengeResponseAntiSpoofCheck, ...] = (),
        tier3_checks: tuple[AsyncAntiSpoofCheck, ...] = (),
    ) -> None:
        self._cfg = settings
        self._tier1 = tier1_checks
        self._tier2 = tier2_checks
        self._tier3 = tier3_checks

    def run_sync(
        self,
        audio: ProcessedAudio,
        liveness_token: str | None = None,
        profile: str | None = None,
    ) -> PipelineResult:
        """Run Tier 1 and Tier 2 checks synchronously.

        Short-circuits if any tier returns SPOOF.

        Args:
            audio: Pre-processed audio.
            liveness_token: Optional liveness token for challenge-response checks.
            profile: Active profile name for audit trail.

        Returns:
            Complete pipeline result with per-tier details.
        """
        start = time.perf_counter()
        tier_results: list[TierResult] = []

        # --- Tier 1 ---
        if self._cfg.tier1_enabled and self._tier1:
            tier1_result = self._run_tier(
                self._tier1, audio, TierName.TIER1_SPECTRAL, liveness_token,
            )
            tier_results.append(tier1_result)

            if tier1_result.verdict is SpoofVerdict.SPOOF:
                logger.warning(
                    "antispoof.pipeline.gated",
                    tier="TIER1",
                    sha256=audio.sha256_hex,
                )
                return PipelineResult(
                    verdict=SpoofVerdict.SPOOF,
                    tier_results=tuple(tier_results),
                    total_latency_ms=(time.perf_counter() - start) * 1000,
                    profile=profile,
                    sha256_hex=audio.sha256_hex,
                )

        # --- Tier 2 ---
        tier2_active = (
            (self._cfg.tier2_neural_enabled or self._cfg.tier2_challenge_enabled)
            and self._tier2
        )
        if tier2_active:
            tier2_result = self._run_tier(
                self._tier2, audio, TierName.TIER2_NEURAL, liveness_token,
            )
            tier_results.append(tier2_result)

            if tier2_result.verdict is SpoofVerdict.SPOOF:
                logger.warning(
                    "antispoof.pipeline.gated",
                    tier="TIER2",
                    sha256=audio.sha256_hex,
                )
                return PipelineResult(
                    verdict=SpoofVerdict.SPOOF,
                    tier_results=tuple(tier_results),
                    total_latency_ms=(time.perf_counter() - start) * 1000,
                    profile=profile,
                    sha256_hex=audio.sha256_hex,
                )

        # --- Aggregate ---
        all_verdicts = [tr.verdict for tr in tier_results]
        final_verdict = aggregate_verdicts(all_verdicts) if all_verdicts else SpoofVerdict.SKIPPED

        total_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "antispoof.pipeline.done",
            verdict=final_verdict.value,
            total_latency_ms=round(total_ms, 2),
            sha256=audio.sha256_hex,
        )

        return PipelineResult(
            verdict=final_verdict,
            tier_results=tuple(tier_results),
            total_latency_ms=total_ms,
            profile=profile,
            sha256_hex=audio.sha256_hex,
        )

    async def dispatch_tier3(
        self,
        audio: ProcessedAudio,
        pipeline_result: PipelineResult,
    ) -> str | None:
        """Fire-and-forget Tier 3 async checks.

        Returns a task ID if Tier 3 checks were dispatched, or None.
        """
        import asyncio

        if not self._cfg.tier3_enabled or not self._tier3:
            return None

        task_id = str(uuid.uuid4())

        async def _run_tier3() -> None:
            for check in self._tier3:
                try:
                    result = await check.run_async(audio)
                    logger.info(
                        "antispoof.tier3.check.done",
                        check_name=result.check_name,
                        verdict=result.verdict.value,
                        task_id=task_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "antispoof.tier3.check.error",
                        check_name=check.check_name,
                        error=str(exc),
                        task_id=task_id,
                    )

        asyncio.create_task(_run_tier3())
        return task_id

    @staticmethod
    def _run_tier(
        checks: tuple[AntiSpoofCheck | ChallengeResponseAntiSpoofCheck, ...],
        audio: ProcessedAudio,
        tier_name: TierName,
        liveness_token: str | None,
    ) -> TierResult:
        """Run all checks in a tier and aggregate their verdicts."""
        start = time.perf_counter()
        results: list[CheckResult] = []

        for check in checks:
            if isinstance(check, ChallengeResponseAntiSpoofCheck) and liveness_token:
                result = check.run_with_token(audio, liveness_token)
            else:
                result = check.run(audio)
            results.append(result)

        verdicts = [r.verdict for r in results]
        tier_verdict = aggregate_verdicts(verdicts)
        gated = tier_verdict is SpoofVerdict.SPOOF

        return TierResult(
            tier=tier_name,
            verdict=tier_verdict,
            checks=tuple(results),
            latency_ms=(time.perf_counter() - start) * 1000,
            gated=gated,
        )
