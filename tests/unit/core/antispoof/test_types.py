"""Tests for anti-spoofing data types."""

from __future__ import annotations

from vozid.core.antispoof._types import (
    CheckResult,
    PipelineResult,
    SpoofVerdict,
    TierName,
    TierResult,
    aggregate_verdicts,
)


class TestSpoofVerdict:
    def test_all_values(self) -> None:
        assert set(SpoofVerdict) == {
            SpoofVerdict.GENUINE,
            SpoofVerdict.SPOOF,
            SpoofVerdict.INCONCLUSIVE,
            SpoofVerdict.SKIPPED,
            SpoofVerdict.ERROR,
        }


class TestTierName:
    def test_all_tiers(self) -> None:
        assert set(TierName) == {
            TierName.TIER1_SPECTRAL,
            TierName.TIER2_NEURAL,
            TierName.TIER2_CHALLENGE,
            TierName.TIER3_FORENSIC,
        }


class TestCheckResult:
    def test_creation(self) -> None:
        cr = CheckResult(
            check_name="test",
            tier=TierName.TIER1_SPECTRAL,
            verdict=SpoofVerdict.GENUINE,
            confidence=0.95,
            latency_ms=10.5,
        )
        assert cr.check_name == "test"
        assert cr.confidence == 0.95
        assert cr.details == {}

    def test_frozen(self) -> None:
        cr = CheckResult(
            check_name="test",
            tier=TierName.TIER1_SPECTRAL,
            verdict=SpoofVerdict.GENUINE,
            confidence=0.95,
            latency_ms=10.5,
        )
        import pytest

        with pytest.raises(AttributeError):
            cr.confidence = 0.5  # type: ignore[misc]


class TestTierResult:
    def test_creation(self) -> None:
        tr = TierResult(
            tier=TierName.TIER1_SPECTRAL,
            verdict=SpoofVerdict.GENUINE,
            checks=(),
            latency_ms=15.0,
        )
        assert tr.gated is False

    def test_gated(self) -> None:
        tr = TierResult(
            tier=TierName.TIER1_SPECTRAL,
            verdict=SpoofVerdict.SPOOF,
            checks=(),
            latency_ms=15.0,
            gated=True,
        )
        assert tr.gated is True


class TestPipelineResult:
    def test_to_evidence_dict(self) -> None:
        cr = CheckResult(
            check_name="spectral",
            tier=TierName.TIER1_SPECTRAL,
            verdict=SpoofVerdict.GENUINE,
            confidence=0.9,
            latency_ms=5.0,
        )
        tr = TierResult(
            tier=TierName.TIER1_SPECTRAL,
            verdict=SpoofVerdict.GENUINE,
            checks=(cr,),
            latency_ms=5.0,
        )
        pr = PipelineResult(
            verdict=SpoofVerdict.GENUINE,
            tier_results=(tr,),
            total_latency_ms=5.0,
            profile="A",
            sha256_hex="abc123",
        )
        evidence = pr.to_evidence_dict()
        assert evidence["antispoof_verdict"] == "GENUINE"
        assert len(evidence["antispoof_tiers"]) == 1
        assert evidence["antispoof_tiers"][0]["checks"][0]["check_name"] == "spectral"
        assert evidence["forensic_task_id"] is None

    def test_forensic_task_id(self) -> None:
        pr = PipelineResult(
            verdict=SpoofVerdict.GENUINE,
            tier_results=(),
            total_latency_ms=1.0,
            profile=None,
            sha256_hex="abc",
            forensic_task_id="task-123",
        )
        assert pr.forensic_task_id == "task-123"
        assert pr.to_evidence_dict()["forensic_task_id"] == "task-123"


class TestAggregateVerdicts:
    def test_empty_returns_skipped(self) -> None:
        assert aggregate_verdicts([]) is SpoofVerdict.SKIPPED

    def test_all_genuine(self) -> None:
        assert aggregate_verdicts([SpoofVerdict.GENUINE, SpoofVerdict.GENUINE]) is SpoofVerdict.GENUINE

    def test_spoof_wins(self) -> None:
        assert aggregate_verdicts(
            [SpoofVerdict.GENUINE, SpoofVerdict.SPOOF],
        ) is SpoofVerdict.SPOOF

    def test_inconclusive_over_error(self) -> None:
        assert aggregate_verdicts(
            [SpoofVerdict.ERROR, SpoofVerdict.INCONCLUSIVE],
        ) is SpoofVerdict.INCONCLUSIVE

    def test_error_over_skipped(self) -> None:
        assert aggregate_verdicts(
            [SpoofVerdict.SKIPPED, SpoofVerdict.ERROR],
        ) is SpoofVerdict.ERROR

    def test_skipped_over_genuine(self) -> None:
        assert aggregate_verdicts(
            [SpoofVerdict.GENUINE, SpoofVerdict.SKIPPED],
        ) is SpoofVerdict.SKIPPED

    def test_severity_order(self) -> None:
        """SPOOF > INCONCLUSIVE > ERROR > SKIPPED > GENUINE."""
        all_verdicts = [
            SpoofVerdict.GENUINE,
            SpoofVerdict.SKIPPED,
            SpoofVerdict.ERROR,
            SpoofVerdict.INCONCLUSIVE,
            SpoofVerdict.SPOOF,
        ]
        assert aggregate_verdicts(all_verdicts) is SpoofVerdict.SPOOF
