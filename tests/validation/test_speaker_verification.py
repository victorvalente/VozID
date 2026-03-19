"""Speaker verification model validation tests.

These tests exercise the **real** ECAPA-TDNN model against hundreds of
genuine and impostor voice trials from LibriSpeech test-clean (40 speakers,
CC-BY-4.0).  They validate that the biometric system can actually
discriminate between different speakers using real human speech.

Prerequisites
-------------
1. Download the dataset (~346 MB, one-time)::

       python -m tests.validation.datasets.registry --download

2. Run with the ``validation`` marker::

       pytest -m validation -v

   Regular tests are unaffected — run ``pytest -m 'not validation'`` or
   simply ``pytest tests/unit/ tests/integration/`` to skip these.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tests.validation.metrics.biometric import BiometricReport, TrialResult


# ---------------------------------------------------------------------------
# Genuine trials — same speaker, different utterances
# ---------------------------------------------------------------------------


@pytest.mark.validation
class TestGenuineTrials:
    """Same speaker, different utterances should produce HIGH scores."""

    def test_genuine_scores_are_high(
        self, trial_results_genuine: list[TrialResult],
    ) -> None:
        scores = [r.score for r in trial_results_genuine]
        mean = statistics.mean(scores)
        assert mean > 0.5, (
            f"Genuine mean score {mean:.4f} is too low — the model is not "
            f"recognising same-speaker pairs reliably."
        )

    def test_genuine_acceptance_rate(
        self,
        trial_results_genuine: list[TrialResult],
        operating_threshold: float,
    ) -> None:
        accepted = sum(
            1 for r in trial_results_genuine if r.score >= operating_threshold
        )
        rate = accepted / len(trial_results_genuine)
        assert rate >= 0.80, (
            f"Genuine acceptance rate {rate:.2%} is below 80% — "
            f"too many legitimate speakers are being wrongly rejected."
        )

    def test_no_genuine_trial_scores_zero(
        self, trial_results_genuine: list[TrialResult],
    ) -> None:
        """No same-speaker comparison should produce a near-zero score."""
        for r in trial_results_genuine:
            assert r.score > 0.1, (
                f"Genuine trial scored {r.score:.4f} for speaker "
                f"{r.trial.enrollment_speaker_id} — this is anomalously low."
            )


# ---------------------------------------------------------------------------
# Impostor trials — different speakers
# ---------------------------------------------------------------------------


@pytest.mark.validation
class TestImpostorTrials:
    """Different speakers should produce LOW scores."""

    def test_impostor_scores_are_low(
        self, trial_results_impostor: list[TrialResult],
    ) -> None:
        scores = [r.score for r in trial_results_impostor]
        mean = statistics.mean(scores)
        assert mean < 0.5, (
            f"Impostor mean score {mean:.4f} is too high — the model is not "
            f"separating different speakers."
        )

    def test_impostor_rejection_rate(
        self,
        trial_results_impostor: list[TrialResult],
        operating_threshold: float,
    ) -> None:
        rejected = sum(
            1 for r in trial_results_impostor if r.score < operating_threshold
        )
        rate = rejected / len(trial_results_impostor)
        assert rate >= 0.95, (
            f"Impostor rejection rate {rate:.2%} is below 95% — "
            f"too many impostors are being wrongly accepted."
        )


# ---------------------------------------------------------------------------
# Score separation — distributions should be well-separated
# ---------------------------------------------------------------------------


@pytest.mark.validation
class TestScoreSeparation:
    """Genuine and impostor score distributions must be clearly separated."""

    def test_genuine_mean_exceeds_impostor_mean(
        self,
        genuine_scores: list[float],
        impostor_scores: list[float],
    ) -> None:
        g_mean = statistics.mean(genuine_scores)
        i_mean = statistics.mean(impostor_scores)
        assert g_mean > i_mean, (
            f"Genuine mean ({g_mean:.4f}) should exceed impostor mean "
            f"({i_mean:.4f}) — the model has no discriminative power."
        )

    def test_score_gap(
        self,
        genuine_scores: list[float],
        impostor_scores: list[float],
    ) -> None:
        """The gap between the distribution means should be substantial."""
        gap = statistics.mean(genuine_scores) - statistics.mean(impostor_scores)
        assert gap > 0.10, (
            f"Score gap {gap:.4f} is too small — genuine and impostor "
            f"distributions overlap heavily."
        )

    def test_genuine_min_above_impostor_median(
        self,
        genuine_scores: list[float],
        impostor_scores: list[float],
    ) -> None:
        g_min = min(genuine_scores)
        i_median = statistics.median(impostor_scores)
        assert g_min > i_median, (
            f"Worst genuine score ({g_min:.4f}) should be above impostor "
            f"median ({i_median:.4f})."
        )


# ---------------------------------------------------------------------------
# Equal Error Rate
# ---------------------------------------------------------------------------


@pytest.mark.validation
class TestEqualErrorRate:
    """EER should be within acceptable bounds for ECAPA-TDNN on clean speech."""

    def test_eer_is_valid(self, biometric_report: BiometricReport) -> None:
        assert 0.0 <= biometric_report.eer <= 1.0

    def test_eer_below_threshold(self, biometric_report: BiometricReport) -> None:
        assert biometric_report.eer < 0.15, (
            f"EER {biometric_report.eer:.2%} exceeds 15% — unacceptable for "
            f"ECAPA-TDNN on clean speech data."
        )


# ---------------------------------------------------------------------------
# Operating point — FAR/FRR at the configured threshold
# ---------------------------------------------------------------------------


@pytest.mark.validation
class TestOperatingPoint:
    """FAR and FRR at the default decision threshold."""

    def test_far_at_threshold(self, biometric_report: BiometricReport) -> None:
        assert biometric_report.far_at_threshold < 0.05, (
            f"FAR {biometric_report.far_at_threshold:.2%} exceeds 5% — "
            f"too many impostors are accepted at the operating threshold."
        )

    def test_frr_at_threshold(self, biometric_report: BiometricReport) -> None:
        assert biometric_report.frr_at_threshold < 0.30, (
            f"FRR {biometric_report.frr_at_threshold:.2%} exceeds 30% — "
            f"too many legitimate speakers are rejected at the operating threshold."
        )


# ---------------------------------------------------------------------------
# Report generation and provenance
# ---------------------------------------------------------------------------


@pytest.mark.validation
class TestReportGeneration:
    """Validation report is saved with full provenance metadata."""

    def test_report_saved(
        self,
        biometric_report: BiometricReport,
        report_path: Path,
    ) -> None:
        biometric_report.save(report_path)
        assert report_path.exists(), "Report file was not written."

    def test_report_contains_provenance(
        self, biometric_report: BiometricReport,
    ) -> None:
        d = biometric_report.to_dict()
        manifest = d["dataset_manifest"]
        assert manifest["name"] == "librispeech-test-clean"
        assert manifest["license"] == "CC-BY-4.0"
        assert manifest["source_url"].startswith("https://")
        assert manifest["citation"] != ""

    def test_report_contains_all_trial_results(
        self, biometric_report: BiometricReport,
    ) -> None:
        assert len(biometric_report.trial_results) == biometric_report.num_total

    def test_report_has_score_distributions(
        self, biometric_report: BiometricReport,
    ) -> None:
        assert biometric_report.genuine_scores.count > 0
        assert biometric_report.impostor_scores.count > 0

    def test_report_has_timing_info(
        self, biometric_report: BiometricReport,
    ) -> None:
        assert biometric_report.total_time_sec > 0
        assert biometric_report.mean_trial_latency_ms > 0

    def test_report_has_model_info(
        self, biometric_report: BiometricReport,
    ) -> None:
        assert biometric_report.model_source == "speechbrain/spkrec-ecapa-voxceleb"
        assert biometric_report.embedding_dim == 192
