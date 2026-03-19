"""Session-scoped fixtures for model validation tests.

These fixtures load the **real** ECAPA-TDNN model and real audio data
from LibriSpeech.  They are session-scoped to avoid re-downloading
and re-loading on every test function.

To download the dataset before running tests::

    python -m tests.validation.datasets.registry --download
"""

from __future__ import annotations

import datetime
import hashlib
import time
from pathlib import Path

import pytest

from config.settings import AudioSettings, BiometricsSettings
from tests.validation.datasets.librispeech import LibriSpeechTestClean, Trial, TrialList
from tests.validation.metrics.biometric import (
    BiometricReport,
    ScoreDistribution,
    TrialResult,
    compute_eer,
    compute_far_frr,
)
from vozid.core.biometrics import SpeakerEncoder
from vozid.core.dsp import AudioProcessor


# ---------------------------------------------------------------------------
# Dataset fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def librispeech() -> LibriSpeechTestClean:
    """Return the LibriSpeech test-clean manager.

    Skips the entire session if the dataset has not been downloaded.
    """
    ds = LibriSpeechTestClean()
    if not ds.is_available:
        pytest.skip(
            "LibriSpeech test-clean not downloaded. "
            "Run: python -m tests.validation.datasets.registry --download"
        )
    return ds


# ---------------------------------------------------------------------------
# Real model fixtures (no mocking!)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def real_audio_processor() -> AudioProcessor:
    """Real AudioProcessor with real WebRTC VAD — no mocking."""
    return AudioProcessor(AudioSettings())


@pytest.fixture(scope="session")
def real_speaker_encoder() -> SpeakerEncoder:
    """Real SpeakerEncoder with the actual ECAPA-TDNN model loaded.

    This eagerly loads the ~90 MB model so that any download/load
    failures surface immediately rather than mid-test.
    """
    encoder = SpeakerEncoder(BiometricsSettings())
    encoder.load_model()
    return encoder


# ---------------------------------------------------------------------------
# Trial generation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def trial_list(librispeech: LibriSpeechTestClean) -> TrialList:
    """Generate a deterministic set of genuine + impostor trial pairs."""
    return librispeech.generate_trials(
        genuine_per_speaker=3,
        impostors_per_speaker=10,
        seed=42,
    )


# ---------------------------------------------------------------------------
# Trial execution — run every trial once, cache the results
# ---------------------------------------------------------------------------


def _run_trial(
    trial: Trial,
    processor: AudioProcessor,
    encoder: SpeakerEncoder,
) -> TrialResult:
    """Execute a single verification trial and return the result."""
    t0 = time.perf_counter()

    # Load and process enrollment audio
    enroll_bytes = trial.enrollment_path.read_bytes()
    enroll_hash = hashlib.sha256(enroll_bytes).hexdigest()
    enroll_audio = processor.process(enroll_bytes)
    enroll_emb = encoder.extract_embedding(enroll_audio)

    # Load and process probe audio
    probe_bytes = trial.probe_path.read_bytes()
    probe_hash = hashlib.sha256(probe_bytes).hexdigest()
    probe_audio = processor.process(probe_bytes)
    probe_emb = encoder.extract_embedding(probe_audio)

    # Compare
    result = encoder.verify(enroll_emb, probe_emb)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return TrialResult(
        trial=trial,
        score=result.score,
        raw_score=result.raw_score,
        decision=result.decision.value,
        enrollment_sha256=enroll_hash,
        probe_sha256=probe_hash,
        latency_ms=elapsed_ms,
    )


@pytest.fixture(scope="session")
def all_trial_results(
    trial_list: TrialList,
    real_audio_processor: AudioProcessor,
    real_speaker_encoder: SpeakerEncoder,
) -> list[TrialResult]:
    """Execute every trial in the list and return all results.

    This is the most expensive fixture — it processes hundreds of
    audio files through the real DSP pipeline and ECAPA-TDNN model.
    """
    results: list[TrialResult] = []
    total = len(trial_list.trials)
    for i, trial in enumerate(trial_list.trials, 1):
        if i % 50 == 0 or i == total:
            print(f"  Trial {i}/{total} ...")
        results.append(
            _run_trial(trial, real_audio_processor, real_speaker_encoder),
        )
    return results


# ---------------------------------------------------------------------------
# Derived fixtures for convenience
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def trial_results_genuine(all_trial_results: list[TrialResult]) -> list[TrialResult]:
    """Only genuine (same-speaker) trial results."""
    return [r for r in all_trial_results if r.trial.expected_same_speaker]


@pytest.fixture(scope="session")
def trial_results_impostor(all_trial_results: list[TrialResult]) -> list[TrialResult]:
    """Only impostor (cross-speaker) trial results."""
    return [r for r in all_trial_results if not r.trial.expected_same_speaker]


@pytest.fixture(scope="session")
def genuine_scores(trial_results_genuine: list[TrialResult]) -> list[float]:
    return [r.score for r in trial_results_genuine]


@pytest.fixture(scope="session")
def impostor_scores(trial_results_impostor: list[TrialResult]) -> list[float]:
    return [r.score for r in trial_results_impostor]


@pytest.fixture(scope="session")
def operating_threshold() -> float:
    """The default similarity threshold from BiometricsSettings."""
    return BiometricsSettings().similarity_threshold


@pytest.fixture(scope="session")
def biometric_report(
    trial_list: TrialList,
    all_trial_results: list[TrialResult],
    genuine_scores: list[float],
    impostor_scores: list[float],
    operating_threshold: float,
) -> BiometricReport:
    """Build the full biometric evaluation report."""
    eer, eer_threshold = compute_eer(genuine_scores, impostor_scores)
    far, frr = compute_far_frr(genuine_scores, impostor_scores, operating_threshold)

    total_time = sum(r.latency_ms for r in all_trial_results) / 1000
    mean_latency = (
        sum(r.latency_ms for r in all_trial_results) / len(all_trial_results)
        if all_trial_results
        else 0.0
    )

    settings = BiometricsSettings()

    return BiometricReport(
        dataset_manifest=trial_list.dataset_manifest.to_dict(),
        trial_list_seed=trial_list.seed,
        generated_at=datetime.datetime.now(datetime.UTC).isoformat(),
        num_genuine=trial_list.num_genuine,
        num_impostor=trial_list.num_impostor,
        num_total=len(all_trial_results),
        genuine_scores=ScoreDistribution.from_scores(genuine_scores),
        impostor_scores=ScoreDistribution.from_scores(impostor_scores),
        operating_threshold=operating_threshold,
        far_at_threshold=far,
        frr_at_threshold=frr,
        eer=eer,
        eer_threshold=eer_threshold,
        total_time_sec=total_time,
        mean_trial_latency_ms=mean_latency,
        model_source=settings.model_source,
        embedding_dim=settings.embedding_dim,
        trial_results=[r.to_dict() for r in all_trial_results],
    )


@pytest.fixture(scope="session")
def report_path() -> Path:
    """Path for saving the validation report."""
    reports_dir = Path(__file__).parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
    return reports_dir / f"speaker_verification_{timestamp}.json"
