"""Dataset loader — iterate over audio files from external datasets.

Provides a unified interface for walking dataset directories and yielding
audio file paths with speaker/label metadata, regardless of the dataset's
internal structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from vozid.datasets.catalog import AudioFormat, DatasetCatalog, DatasetInfo


@dataclass(frozen=True, slots=True)
class AudioSample:
    """A single audio file with associated metadata."""

    path: Path
    speaker_id: str | None
    label: str | None
    dataset_slug: str
    format: AudioFormat


# ---------------------------------------------------------------------------
# Layout parsers — each dataset has its own directory convention
# ---------------------------------------------------------------------------


def _parse_librispeech(root: Path, slug: str) -> Iterator[AudioSample]:
    """Parse LibriSpeech layout: <speaker>/<chapter>/<speaker>-<chapter>-<utt>.flac"""
    for speaker_dir in sorted(root.iterdir()):
        if not speaker_dir.is_dir():
            continue
        for chapter_dir in sorted(speaker_dir.iterdir()):
            if not chapter_dir.is_dir():
                continue
            for flac in sorted(chapter_dir.glob("*.flac")):
                yield AudioSample(
                    path=flac,
                    speaker_id=speaker_dir.name,
                    label=None,
                    dataset_slug=slug,
                    format=AudioFormat.FLAC,
                )


def _parse_flat_speaker_dirs(
    root: Path,
    slug: str,
    extensions: tuple[str, ...],
) -> Iterator[AudioSample]:
    """Parse flat layout: <speaker_id>/<audio_files>."""
    for speaker_dir in sorted(root.iterdir()):
        if not speaker_dir.is_dir():
            continue
        for f in sorted(speaker_dir.rglob("*")):
            if f.is_file() and f.suffix.lower().lstrip(".") in extensions:
                fmt = AudioFormat(f.suffix.lower().lstrip("."))
                yield AudioSample(
                    path=f,
                    speaker_id=speaker_dir.name,
                    label=None,
                    dataset_slug=slug,
                    format=fmt,
                )


def _parse_labelled_dirs(
    root: Path,
    slug: str,
    extensions: tuple[str, ...],
) -> Iterator[AudioSample]:
    """Parse label-based layout: <label>/<audio_files> (e.g. real/fake)."""
    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue
        for f in sorted(label_dir.rglob("*")):
            if f.is_file() and f.suffix.lower().lstrip(".") in extensions:
                fmt = AudioFormat(f.suffix.lower().lstrip("."))
                yield AudioSample(
                    path=f,
                    speaker_id=None,
                    label=label_dir.name,
                    dataset_slug=slug,
                    format=fmt,
                )


def _parse_generic(
    root: Path,
    slug: str,
    extensions: tuple[str, ...],
) -> Iterator[AudioSample]:
    """Fallback: recursively yield all audio files without structure assumptions."""
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower().lstrip(".") in extensions:
            fmt = AudioFormat(f.suffix.lower().lstrip("."))
            # Try to extract speaker_id from filename (common pattern: spkXXX_utt.wav)
            speaker_id = None
            match = re.match(r"^(spk\d+|speaker\d+|id\d+)", f.stem, re.IGNORECASE)
            if match:
                speaker_id = match.group(1)
            yield AudioSample(
                path=f,
                speaker_id=speaker_id,
                label=None,
                dataset_slug=slug,
                format=fmt,
            )


# Slug → parser mapping
_PARSERS: dict[str, str] = {
    "librispeech_test_clean": "librispeech",
    "librispeech_full": "librispeech",
    "voxceleb2": "flat_speaker",
    "tidyvoicex_asv": "flat_speaker",
    "tidyvoicex2_asv": "flat_speaker",
    "cnceleb": "flat_speaker",
    "hi_mia": "flat_speaker",
    "speaker_recognition_kaggle": "flat_speaker",
    "real_vs_fake_deepfake": "labelled",
    "asvspoof5": "labelled",
    "asvspoof2021": "labelled",
    "tensorflow_speech_challenge": "labelled",
}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class DatasetLoader:
    """Unified loader for iterating over audio samples from any dataset.

    Uses the :class:`DatasetCatalog` to resolve paths and select the
    appropriate directory parser for each dataset's layout.

    Usage::

        from config.settings import DatasetSettings
        from vozid.datasets import DatasetCatalog, DatasetLoader

        catalog = DatasetCatalog(DatasetSettings(root_dir="/path/to/Voice_DataBases"))
        loader = DatasetLoader(catalog)

        # Iterate over a specific dataset
        for sample in loader.iter_samples("librispeech_test_clean"):
            print(sample.path, sample.speaker_id)

        # Iterate over all available datasets in a category
        for sample in loader.iter_category("speaker_verification"):
            print(sample.dataset_slug, sample.path)
    """

    def __init__(self, catalog: DatasetCatalog) -> None:
        self._catalog = catalog

    def iter_samples(
        self,
        slug: str,
        *,
        max_samples: int | None = None,
    ) -> Iterator[AudioSample]:
        """Iterate over audio samples from a specific dataset.

        Parameters
        ----------
        slug:
            Dataset slug (e.g. ``"librispeech_test_clean"``).
        max_samples:
            Optional cap on the number of samples to yield.

        Raises
        ------
        KeyError:
            If the slug is not in the catalog.
        FileNotFoundError:
            If the dataset is not available on disk.
        """
        info = self._catalog.by_slug(slug)
        if info is None:
            available = [d.slug for d in self._catalog.all()]
            raise KeyError(
                f"Unknown dataset '{slug}'. Available: {', '.join(available)}"
            )

        path = self._catalog.resolve_path(info)
        if path is None or not path.is_dir():
            raise FileNotFoundError(
                f"Dataset '{slug}' not found on disk. "
                f"Expected at: {path}. "
                f"Set VOZID_DATASET_ROOT_DIR to the Voice_DataBases folder."
            )

        extensions = tuple(fmt.value for fmt in info.audio_formats)
        parser_key = _PARSERS.get(slug, "generic")
        iterator = self._select_parser(parser_key, path, slug, extensions)

        count = 0
        for sample in iterator:
            yield sample
            count += 1
            if max_samples is not None and count >= max_samples:
                return

    def iter_category(
        self,
        category: str,
        *,
        max_samples_per_dataset: int | None = None,
    ) -> Iterator[AudioSample]:
        """Iterate over all available datasets in a category.

        Parameters
        ----------
        category:
            Category name (e.g. ``"speaker_verification"``).
        max_samples_per_dataset:
            Optional cap per individual dataset.
        """
        from vozid.datasets.catalog import DatasetCategory

        cat = DatasetCategory(category)
        for info in self._catalog.by_category(cat):
            if self._catalog.is_available(info):
                yield from self.iter_samples(
                    info.slug,
                    max_samples=max_samples_per_dataset,
                )

    @staticmethod
    def _select_parser(
        key: str,
        root: Path,
        slug: str,
        extensions: tuple[str, ...],
    ) -> Iterator[AudioSample]:
        """Select and invoke the appropriate parser."""
        if key == "librispeech":
            # Walk into the LibriSpeech subdirectory if it exists
            ls_root = root / "LibriSpeech"
            if ls_root.is_dir():
                # Find the actual subset dir (test-clean, train-clean-100, etc.)
                for subset_dir in sorted(ls_root.iterdir()):
                    if subset_dir.is_dir():
                        yield from _parse_librispeech(subset_dir, slug)
            else:
                yield from _parse_librispeech(root, slug)
        elif key == "flat_speaker":
            return _parse_flat_speaker_dirs(root, slug, extensions)
        elif key == "labelled":
            return _parse_labelled_dirs(root, slug, extensions)
        else:
            return _parse_generic(root, slug, extensions)
