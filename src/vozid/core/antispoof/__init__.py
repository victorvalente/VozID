"""Multi-tiered anti-spoofing pipeline for VozID."""

from vozid.core.antispoof._protocols import (
    AntiSpoofCheck,
    AsyncAntiSpoofCheck,
    ChallengeResponseAntiSpoofCheck,
)
from vozid.core.antispoof._types import (
    CheckResult,
    PipelineResult,
    SpoofVerdict,
    TierName,
    TierResult,
    aggregate_verdicts,
)
from vozid.core.antispoof.pipeline import AntiSpoofPipeline
from vozid.core.antispoof.tier1_spectral import SpectralAntiSpoofCheck
from vozid.core.antispoof.tier2_challenge import ChallengeResponseCheck
from vozid.core.antispoof.tier2_neural import DeepAntiSpoofCheck
from vozid.core.antispoof.tier3_forensic import ForensicScanner

__all__ = [
    "AntiSpoofCheck",
    "AntiSpoofPipeline",
    "AsyncAntiSpoofCheck",
    "ChallengeResponseAntiSpoofCheck",
    "ChallengeResponseCheck",
    "CheckResult",
    "DeepAntiSpoofCheck",
    "ForensicScanner",
    "PipelineResult",
    "SpectralAntiSpoofCheck",
    "SpoofVerdict",
    "TierName",
    "TierResult",
    "aggregate_verdicts",
]
