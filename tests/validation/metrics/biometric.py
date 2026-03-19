"""Biometric evaluation metrics.

Computes standard speaker-verification metrics — EER, FAR, FRR, score
distributions — and packages everything into a JSON-serialisable report
with full dataset provenance.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tests.validation.datasets.librispeech import Trial


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TrialResult:
    """Outcome of a single verification trial."""

    trial: Trial
    score: float  # normalised [0, 1]
    raw_score: float  # cosine [-1, 1]
    decision: str  # "ACCEPT" or "REJECT"
    enrollment_sha256: str
    probe_sha256: str
    latency_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "enrollment_path": str(self.trial.enrollment_path),
            "probe_path": str(self.trial.probe_path),
            "expected_same_speaker": self.trial.expected_same_speaker,
            "enrollment_speaker_id": self.trial.enrollment_speaker_id,
            "probe_speaker_id": self.trial.probe_speaker_id,
            "score": self.score,
            "raw_score": self.raw_score,
            "decision": self.decision,
            "enrollment_sha256": self.enrollment_sha256,
            "probe_sha256": self.probe_sha256,
            "latency_ms": self.latency_ms,
        }


@dataclass(frozen=True, slots=True)
class ScoreDistribution:
    """Summary statistics for a set of similarity scores."""

    mean: float
    std: float
    min: float
    max: float
    median: float
    count: int

    @classmethod
    def from_scores(cls, scores: list[float]) -> ScoreDistribution:
        if not scores:
            return cls(mean=0.0, std=0.0, min=0.0, max=0.0, median=0.0, count=0)
        return cls(
            mean=statistics.mean(scores),
            std=statistics.stdev(scores) if len(scores) > 1 else 0.0,
            min=min(scores),
            max=max(scores),
            median=statistics.median(scores),
            count=len(scores),
        )


@dataclass(frozen=True, slots=True)
class BiometricReport:
    """Full evaluation report with provenance and per-trial detail."""

    # Dataset provenance
    dataset_manifest: dict[str, object]
    trial_list_seed: int
    generated_at: str

    # Counts
    num_genuine: int
    num_impostor: int
    num_total: int

    # Score distributions
    genuine_scores: ScoreDistribution
    impostor_scores: ScoreDistribution

    # Metrics at operating threshold
    operating_threshold: float
    far_at_threshold: float
    frr_at_threshold: float

    # EER
    eer: float
    eer_threshold: float

    # Timing
    total_time_sec: float
    mean_trial_latency_ms: float

    # Model info
    model_source: str
    embedding_dim: int

    # Per-trial detail
    trial_results: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save(self, path: Path) -> None:
        """Write the report as indented JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str))


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------


def compute_far_frr(
    genuine_scores: list[float],
    impostor_scores: list[float],
    threshold: float,
) -> tuple[float, float]:
    """Compute FAR and FRR at a specific threshold.

    FAR = (impostors accepted) / (total impostors)
    FRR = (genuines rejected) / (total genuines)

    A trial is "accepted" if score >= threshold.
    """
    if not impostor_scores:
        far = 0.0
    else:
        false_accepts = sum(1 for s in impostor_scores if s >= threshold)
        far = false_accepts / len(impostor_scores)

    if not genuine_scores:
        frr = 0.0
    else:
        false_rejects = sum(1 for s in genuine_scores if s < threshold)
        frr = false_rejects / len(genuine_scores)

    return far, frr


def compute_eer(
    genuine_scores: list[float],
    impostor_scores: list[float],
) -> tuple[float, float]:
    """Compute the Equal Error Rate via threshold sweep.

    The EER is the operating point where FAR == FRR.

    Algorithm:
      1. Collect all unique scores as candidate thresholds, sorted ascending.
      2. For each threshold compute FAR and FRR.
      3. Find the crossing point where FAR crosses FRR (linear interpolation).

    Returns:
        (eer, eer_threshold) — the EER value and the threshold at which it occurs.
    """
    if not genuine_scores or not impostor_scores:
        return 0.0, 0.0

    # Collect candidate thresholds from all scores
    all_scores = sorted(set(genuine_scores + impostor_scores))

    # Compute FAR and FRR at each threshold
    fars: list[float] = []
    frrs: list[float] = []
    for threshold in all_scores:
        far, frr = compute_far_frr(genuine_scores, impostor_scores, threshold)
        fars.append(far)
        frrs.append(frr)

    # Find the crossing point
    # FAR decreases with increasing threshold, FRR increases
    best_eer = 1.0
    best_threshold = all_scores[0]

    for i in range(len(all_scores) - 1):
        # Check if the curves cross in this interval
        if fars[i] >= frrs[i] and fars[i + 1] <= frrs[i + 1]:
            # Linear interpolation to find the crossing point
            far_diff = fars[i] - fars[i + 1]
            frr_diff = frrs[i + 1] - frrs[i]
            total_diff = far_diff + frr_diff

            if total_diff > 0:
                # Fraction of the interval where the crossing occurs
                alpha = (fars[i] - frrs[i]) / total_diff
                eer = fars[i] - alpha * far_diff
                threshold = all_scores[i] + alpha * (all_scores[i + 1] - all_scores[i])
            else:
                eer = (fars[i] + frrs[i]) / 2
                threshold = (all_scores[i] + all_scores[i + 1]) / 2

            if eer < best_eer:
                best_eer = eer
                best_threshold = threshold

    # Fallback: if no crossing found, use the point with smallest |FAR - FRR|
    if best_eer == 1.0:
        diffs = [abs(fars[i] - frrs[i]) for i in range(len(all_scores))]
        best_idx = diffs.index(min(diffs))
        best_eer = (fars[best_idx] + frrs[best_idx]) / 2
        best_threshold = all_scores[best_idx]

    return best_eer, best_threshold
