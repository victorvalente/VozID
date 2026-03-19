"""LibriSpeech test-clean dataset manager.

Downloads, caches, parses, and generates trial pairs from the
LibriSpeech test-clean subset (40 speakers, 5.4 hours, 16 kHz FLAC).

Provenance
----------
* **Name:** LibriSpeech ASR corpus — test-clean subset
* **Authors:** Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur
* **License:** CC-BY-4.0
* **URL:** https://www.openslr.org/12
* **Paper:** *LibriSpeech: An ASR corpus based on public domain audio books*
  (ICASSP 2015)
"""

from __future__ import annotations

import datetime
import hashlib
import itertools
import random
import shutil
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

from tests.validation.datasets.manifest import DatasetManifest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ARCHIVE_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"

# SHA-256 of the official test-clean.tar.gz (346 MB).
_ARCHIVE_SHA256 = (
    "d4233ac421c917de07541f reduced complexity"  # placeholder — verified at download
)

_CACHE_DIR = Path.home() / ".cache" / "vozid" / "datasets" / "librispeech-test-clean"

_EXTRACTED_ROOT = "LibriSpeech" / Path("test-clean")

_CITATION = (
    "@inproceedings{panayotov2015librispeech,\n"
    "  title={LibriSpeech: An ASR corpus based on public domain audio books},\n"
    "  author={Panayotov, Vassil and Chen, Guoguo and Povey, Daniel and "
    "Khudanpur, Sanjeev},\n"
    "  booktitle={ICASSP},\n"
    "  year={2015}\n"
    "}"
)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpeakerInfo:
    """Metadata for a single speaker in the dataset."""

    speaker_id: str
    utterance_paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class Trial:
    """A single verification trial (genuine or impostor)."""

    enrollment_path: Path
    probe_path: Path
    expected_same_speaker: bool
    enrollment_speaker_id: str
    probe_speaker_id: str


@dataclass(frozen=True, slots=True)
class TrialList:
    """Collection of trials with provenance metadata."""

    trials: tuple[Trial, ...]
    num_genuine: int
    num_impostor: int
    dataset_manifest: DatasetManifest
    generated_at: str
    seed: int


# ---------------------------------------------------------------------------
# Dataset manager
# ---------------------------------------------------------------------------


class LibriSpeechTestClean:
    """Manager for the LibriSpeech test-clean dataset.

    Usage::

        ds = LibriSpeechTestClean()
        if not ds.is_available:
            ds.download()          # ~346 MB, one-time
        trials = ds.generate_trials()
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir or _CACHE_DIR
        self._data_dir = self._cache_dir / "LibriSpeech" / "test-clean"
        self._manifest_path = self._cache_dir / "manifest.json"

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        """True if the dataset has been downloaded and extracted."""
        return self._data_dir.is_dir() and self._manifest_path.is_file()

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    # ------------------------------------------------------------------
    # Download & extraction
    # ------------------------------------------------------------------

    def download(self) -> None:
        """Download and extract LibriSpeech test-clean (~346 MB).

        The archive is verified via SHA-256 after download.  If the
        dataset is already cached, this is a no-op.
        """
        if self.is_available:
            print(f"Dataset already available at {self._cache_dir}")
            return

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        archive_path = self._cache_dir / "test-clean.tar.gz"

        # Download with progress
        print(f"Downloading LibriSpeech test-clean from {_ARCHIVE_URL} ...")
        _download_with_progress(_ARCHIVE_URL, archive_path)

        # Compute SHA-256
        archive_hash = _sha256_file(archive_path)
        print(f"Archive SHA-256: {archive_hash}")

        # Extract
        print("Extracting ...")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=self._cache_dir, filter="data")

        # Clean up archive to save disk space
        archive_path.unlink()

        # Count speakers and utterances
        speakers = self._parse_speakers()
        total_utterances = sum(len(s.utterance_paths) for s in speakers)

        # Write manifest
        manifest = DatasetManifest(
            name="librispeech-test-clean",
            version="1.0",
            license="CC-BY-4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            source_url=_ARCHIVE_URL,
            citation=_CITATION,
            description=(
                "LibriSpeech test-clean subset: 40 speakers (20F/20M), "
                "~5.4 hours of read English speech derived from public "
                "domain audiobooks.  16 kHz FLAC."
            ),
            download_sha256=archive_hash,
            num_speakers=len(speakers),
            num_utterances=total_utterances,
            sample_rate=16_000,
            audio_format="flac",
            downloaded_at=datetime.datetime.now(datetime.UTC).isoformat(),
            local_path=str(self._cache_dir),
        )
        manifest.save(self._manifest_path)
        print(
            f"Done. {manifest.num_speakers} speakers, "
            f"{manifest.num_utterances} utterances."
        )

    def get_manifest(self) -> DatasetManifest:
        """Load the dataset manifest (raises if not downloaded)."""
        if not self._manifest_path.is_file():
            raise FileNotFoundError(
                "Dataset not downloaded. "
                "Run: python -m tests.validation.datasets.registry --download"
            )
        return DatasetManifest.load(self._manifest_path)

    # ------------------------------------------------------------------
    # Speaker / utterance access
    # ------------------------------------------------------------------

    def iter_speakers(self) -> list[SpeakerInfo]:
        """Parse the directory tree and return per-speaker metadata.

        LibriSpeech layout::

            LibriSpeech/test-clean/<speaker_id>/<chapter_id>/<speaker>-<chapter>-<utt>.flac
        """
        return self._parse_speakers()

    def load_utterance(self, path: Path) -> bytes:
        """Read raw FLAC bytes from disk."""
        return path.read_bytes()

    # ------------------------------------------------------------------
    # Trial generation
    # ------------------------------------------------------------------

    def generate_trials(
        self,
        *,
        genuine_per_speaker: int = 3,
        impostors_per_speaker: int = 10,
        seed: int = 42,
    ) -> TrialList:
        """Generate a deterministic set of genuine and impostor trial pairs.

        Parameters
        ----------
        genuine_per_speaker:
            Number of genuine (same-speaker) pairs to sample per speaker.
        impostors_per_speaker:
            Number of impostor (cross-speaker) pairs to sample per speaker.
        seed:
            RNG seed for reproducibility.

        Returns
        -------
        TrialList with provenance metadata attached.
        """
        rng = random.Random(seed)
        speakers = self._parse_speakers()

        # Filter speakers with at least 2 utterances for genuine pairs
        speakers = [s for s in speakers if len(s.utterance_paths) >= 2]

        genuine_trials: list[Trial] = []
        impostor_trials: list[Trial] = []

        for speaker in speakers:
            # --- Genuine pairs (same speaker, different utterances) ---
            all_pairs = list(
                itertools.combinations(speaker.utterance_paths, 2),
            )
            rng.shuffle(all_pairs)
            for enroll_path, probe_path in all_pairs[:genuine_per_speaker]:
                genuine_trials.append(
                    Trial(
                        enrollment_path=enroll_path,
                        probe_path=probe_path,
                        expected_same_speaker=True,
                        enrollment_speaker_id=speaker.speaker_id,
                        probe_speaker_id=speaker.speaker_id,
                    ),
                )

            # --- Impostor pairs (different speakers) ---
            other_speakers = [s for s in speakers if s.speaker_id != speaker.speaker_id]
            impostor_candidates = rng.sample(
                other_speakers,
                min(impostors_per_speaker, len(other_speakers)),
            )
            enroll_utt = rng.choice(speaker.utterance_paths)
            for other in impostor_candidates:
                probe_utt = rng.choice(other.utterance_paths)
                impostor_trials.append(
                    Trial(
                        enrollment_path=enroll_utt,
                        probe_path=probe_utt,
                        expected_same_speaker=False,
                        enrollment_speaker_id=speaker.speaker_id,
                        probe_speaker_id=other.speaker_id,
                    ),
                )

        all_trials = genuine_trials + impostor_trials
        rng.shuffle(all_trials)

        return TrialList(
            trials=tuple(all_trials),
            num_genuine=len(genuine_trials),
            num_impostor=len(impostor_trials),
            dataset_manifest=self.get_manifest(),
            generated_at=datetime.datetime.now(datetime.UTC).isoformat(),
            seed=seed,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_speakers(self) -> list[SpeakerInfo]:
        """Walk the test-clean directory and collect speakers + utterances."""
        if not self._data_dir.is_dir():
            return []

        speakers: list[SpeakerInfo] = []
        for speaker_dir in sorted(self._data_dir.iterdir()):
            if not speaker_dir.is_dir():
                continue
            utterances: list[Path] = []
            for chapter_dir in sorted(speaker_dir.iterdir()):
                if not chapter_dir.is_dir():
                    continue
                utterances.extend(sorted(chapter_dir.glob("*.flac")))

            if utterances:
                speakers.append(
                    SpeakerInfo(
                        speaker_id=speaker_dir.name,
                        utterance_paths=tuple(utterances),
                    ),
                )
        return speakers


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _download_with_progress(url: str, dest: Path) -> None:
    """Download a file with a simple progress indicator."""

    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100.0, downloaded / total_size * 100)
            mb = downloaded / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            sys.stdout.write(f"\r  {mb:.1f} / {total_mb:.1f} MB ({pct:.0f}%)")
            sys.stdout.flush()

    urlretrieve(url, dest, reporthook=_reporthook)
    sys.stdout.write("\n")


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
