"""Shared data containers for the anti-spoofing pipeline."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any


class SpoofVerdict(enum.Enum):
    """Outcome of a single anti-spoofing check or aggregated pipeline."""

    GENUINE = "GENUINE"
    SPOOF = "SPOOF"
    INCONCLUSIVE = "INCONCLUSIVE"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"


class TierName(enum.Enum):
    """Named tiers in the anti-spoofing pipeline."""

    TIER1_SPECTRAL = "TIER1_SPECTRAL"
    TIER2_NEURAL = "TIER2_NEURAL"
    TIER2_CHALLENGE = "TIER2_CHALLENGE"
    TIER3_FORENSIC = "TIER3_FORENSIC"


# Severity ranking for verdict aggregation (higher index = more severe).
_VERDICT_SEVERITY: dict[SpoofVerdict, int] = {
    SpoofVerdict.GENUINE: 0,
    SpoofVerdict.SKIPPED: 1,
    SpoofVerdict.ERROR: 2,
    SpoofVerdict.INCONCLUSIVE: 3,
    SpoofVerdict.SPOOF: 4,
}


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of a single anti-spoofing check."""

    check_name: str
    tier: TierName
    verdict: SpoofVerdict
    confidence: float
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TierResult:
    """Aggregated outcome of all checks within a single tier."""

    tier: TierName
    verdict: SpoofVerdict
    checks: tuple[CheckResult, ...]
    latency_ms: float
    gated: bool = False


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Complete outcome of the anti-spoofing pipeline."""

    verdict: SpoofVerdict
    tier_results: tuple[TierResult, ...]
    total_latency_ms: float
    profile: str | None
    sha256_hex: str
    forensic_task_id: str | None = None

    def to_evidence_dict(self) -> dict[str, Any]:
        """Serialise for inclusion in audit receipt evidence."""
        return {
            "antispoof_verdict": self.verdict.value,
            "antispoof_total_latency_ms": round(self.total_latency_ms, 2),
            "antispoof_tiers": [
                {
                    "tier": tr.tier.value,
                    "verdict": tr.verdict.value,
                    "latency_ms": round(tr.latency_ms, 2),
                    "gated": tr.gated,
                    "checks": [
                        {
                            "check_name": cr.check_name,
                            "verdict": cr.verdict.value,
                            "confidence": round(cr.confidence, 4),
                            "latency_ms": round(cr.latency_ms, 2),
                        }
                        for cr in tr.checks
                    ],
                }
                for tr in self.tier_results
            ],
            "forensic_task_id": self.forensic_task_id,
        }


def aggregate_verdicts(verdicts: list[SpoofVerdict]) -> SpoofVerdict:
    """Return the most severe verdict from a list.

    Severity: SPOOF > INCONCLUSIVE > ERROR > SKIPPED > GENUINE.
    """
    if not verdicts:
        return SpoofVerdict.SKIPPED
    return max(verdicts, key=lambda v: _VERDICT_SEVERITY[v])
