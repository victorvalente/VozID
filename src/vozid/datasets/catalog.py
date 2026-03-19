"""Dataset catalog — registry of all known external datasets.

Each dataset is described by a :class:`DatasetInfo` that records its
expected location relative to the Voice_DataBases root, category, audio
format, and other metadata needed for automated discovery and loading.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import DatasetSettings


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class DatasetCategory(str, enum.Enum):
    """Top-level dataset category."""

    SPEAKER_VERIFICATION = "speaker_verification"
    ANTI_SPOOFING = "anti_spoofing"
    SPEECH_RECOGNITION = "speech_recognition"


class AudioFormat(str, enum.Enum):
    """Supported audio file formats."""

    WAV = "wav"
    FLAC = "flac"
    MP3 = "mp3"
    M4A = "m4a"
    OGG = "ogg"
    AAC = "aac"


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    """Immutable description of a dataset in the catalog."""

    name: str
    slug: str
    category: DatasetCategory
    relative_path: str
    audio_formats: tuple[AudioFormat, ...]
    sample_rate: int | None = None
    description: str = ""
    url: str = ""
    license: str = ""
    requires_auth: bool = False
    speakers: int | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

_CATALOG: tuple[DatasetInfo, ...] = (
    # --- Speaker Verification ---
    DatasetInfo(
        name="VoxCeleb2",
        slug="voxceleb2",
        category=DatasetCategory.SPEAKER_VERIFICATION,
        relative_path="speaker_verification/voxceleb2",
        audio_formats=(AudioFormat.M4A,),
        sample_rate=16_000,
        description="Large-scale speaker recognition dataset from celebrity interviews.",
        url="https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html",
        license="CC-BY-SA-4.0 (research)",
        requires_auth=True,
        speakers=6_112,
        tags=("speaker-verification", "speaker-recognition", "large-scale"),
    ),
    DatasetInfo(
        name="TidyVoiceX_ASV",
        slug="tidyvoicex_asv",
        category=DatasetCategory.SPEAKER_VERIFICATION,
        relative_path="speaker_verification/tidyvoicex_asv",
        audio_formats=(AudioFormat.WAV,),
        sample_rate=16_000,
        description="Multilingual speaker verification from Mozilla Common Voice (40 languages).",
        url="https://datacollective.mozillafoundation.org/datasets/cmihtsewu023so207xot1iqqw",
        license="CC-0",
        requires_auth=True,
        speakers=5_000,
        tags=("speaker-verification", "multilingual", "cross-lingual"),
    ),
    DatasetInfo(
        name="TidyVoiceX2_ASV",
        slug="tidyvoicex2_asv",
        category=DatasetCategory.SPEAKER_VERIFICATION,
        relative_path="speaker_verification/tidyvoicex2_asv",
        audio_formats=(AudioFormat.WAV,),
        sample_rate=16_000,
        description="Extended multilingual speaker verification evaluation set.",
        url="https://datacollective.mozillafoundation.org/datasets/cmkv32i5e02tumg07j79d3c35",
        license="CC-0",
        requires_auth=True,
        tags=("speaker-verification", "multilingual", "evaluation"),
    ),
    DatasetInfo(
        name="CN-Celeb",
        slug="cnceleb",
        category=DatasetCategory.SPEAKER_VERIFICATION,
        relative_path="speaker_verification/cnceleb",
        audio_formats=(AudioFormat.WAV,),
        sample_rate=16_000,
        description="Chinese celebrity speaker recognition across 11 genres.",
        url="https://cnceleb.org/dataset",
        license="Research-only",
        requires_auth=True,
        speakers=3_000,
        tags=("speaker-verification", "chinese", "multi-genre"),
    ),
    DatasetInfo(
        name="HI-MIA",
        slug="hi_mia",
        category=DatasetCategory.SPEAKER_VERIFICATION,
        relative_path="speaker_verification/hi_mia",
        audio_formats=(AudioFormat.WAV,),
        sample_rate=16_000,
        description="Far-field text-dependent speaker verification (Hi Mia wake-up word).",
        url="https://www.openslr.org/85/",
        license="Apache-2.0",
        requires_auth=False,
        speakers=340,
        tags=("speaker-verification", "far-field", "text-dependent", "chinese"),
    ),
    DatasetInfo(
        name="Speaker Recognition Audio Dataset",
        slug="speaker_recognition_kaggle",
        category=DatasetCategory.SPEAKER_VERIFICATION,
        relative_path="speaker_verification/speaker_recognition_kaggle",
        audio_formats=(AudioFormat.WAV,),
        description="50-speaker dataset with 60+ min per speaker.",
        url="https://www.kaggle.com/datasets/vjcalling/speaker-recognition-audio-dataset",
        license="Kaggle Terms",
        requires_auth=True,
        speakers=50,
        tags=("speaker-verification", "compact", "prototyping"),
    ),
    # --- Anti-Spoofing ---
    DatasetInfo(
        name="ASVspoof 5",
        slug="asvspoof5",
        category=DatasetCategory.ANTI_SPOOFING,
        relative_path="anti_spoofing/asvspoof5",
        audio_formats=(AudioFormat.FLAC,),
        sample_rate=16_000,
        description="ASVspoof 5 Challenge: CM + SASV tracks for spoofing/deepfake detection.",
        url="https://github.com/asvspoof-challenge/asvspoof5",
        license="Challenge-specific (research)",
        requires_auth=True,
        tags=("anti-spoofing", "deepfake", "challenge", "sasv"),
    ),
    DatasetInfo(
        name="ASVspoof 2021",
        slug="asvspoof2021",
        category=DatasetCategory.ANTI_SPOOFING,
        relative_path="anti_spoofing/asvspoof2021",
        audio_formats=(AudioFormat.FLAC,),
        sample_rate=16_000,
        description="ASVspoof 2021 Challenge: LA, PA, and DF tracks.",
        url="https://www.asvspoof.org/index2021.html",
        license="Challenge-specific (research)",
        requires_auth=True,
        tags=("anti-spoofing", "replay", "tts", "voice-conversion"),
    ),
    DatasetInfo(
        name="Real vs Fake Human Voice (Deepfake)",
        slug="real_vs_fake_deepfake",
        category=DatasetCategory.ANTI_SPOOFING,
        relative_path="anti_spoofing/real_vs_fake_deepfake",
        audio_formats=(AudioFormat.M4A, AudioFormat.MP3),
        description="5,000 clips of real vs AI-generated voice for deepfake detection.",
        url="https://www.kaggle.com/datasets/unidpro/real-vs-fake-human-voice-deepfake-audio",
        license="Kaggle Terms / UniData Pro",
        requires_auth=True,
        speakers=4,
        tags=("anti-spoofing", "deepfake", "binary-classification"),
    ),
    # --- Speech Recognition ---
    DatasetInfo(
        name="LibriSpeech test-clean",
        slug="librispeech_test_clean",
        category=DatasetCategory.SPEECH_RECOGNITION,
        relative_path="speech_recognition/librispeech_test_clean",
        audio_formats=(AudioFormat.FLAC,),
        sample_rate=16_000,
        description="LibriSpeech test-clean subset: 40 speakers, 5.4h, CC-BY-4.0.",
        url="https://www.openslr.org/85/",
        license="CC-BY-4.0",
        requires_auth=False,
        speakers=40,
        tags=("asr", "speaker-verification", "clean", "english"),
    ),
    DatasetInfo(
        name="LibriSpeech (Full)",
        slug="librispeech_full",
        category=DatasetCategory.SPEECH_RECOGNITION,
        relative_path="speech_recognition/librispeech_full",
        audio_formats=(AudioFormat.FLAC,),
        sample_rate=16_000,
        description="Complete LibriSpeech ASR corpus: ~2,500 speakers, 1,000h.",
        url="https://www.openslr.org/12",
        license="CC-BY-4.0",
        requires_auth=False,
        speakers=2_500,
        tags=("asr", "speaker-verification", "large-scale", "english"),
    ),
    DatasetInfo(
        name="TensorFlow Speech Commands",
        slug="tensorflow_speech_challenge",
        category=DatasetCategory.SPEECH_RECOGNITION,
        relative_path="speech_recognition/tensorflow_speech_challenge",
        audio_formats=(AudioFormat.WAV,),
        sample_rate=16_000,
        description="65K+ one-second keyword utterances (30 commands).",
        url="https://www.kaggle.com/c/tensorflow-speech-recognition-challenge",
        license="CC-BY-4.0",
        requires_auth=True,
        tags=("keyword-spotting", "speech-commands", "short-utterances"),
    ),
)


class DatasetCatalog:
    """Read-only catalog of all registered external datasets.

    Discovers which datasets are actually available on disk by checking
    the resolved paths from :class:`DatasetSettings`.
    """

    def __init__(self, settings: DatasetSettings) -> None:
        self._settings = settings
        self._root = Path(settings.root_dir) if settings.root_dir else None

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def all(self) -> tuple[DatasetInfo, ...]:
        """Return all registered datasets."""
        return _CATALOG

    def by_category(self, category: DatasetCategory) -> tuple[DatasetInfo, ...]:
        """Filter datasets by category."""
        return tuple(d for d in _CATALOG if d.category == category)

    def by_slug(self, slug: str) -> DatasetInfo | None:
        """Look up a dataset by its slug."""
        for d in _CATALOG:
            if d.slug == slug:
                return d
        return None

    def by_tag(self, tag: str) -> tuple[DatasetInfo, ...]:
        """Filter datasets that have the given tag."""
        return tuple(d for d in _CATALOG if tag in d.tags)

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def resolve_path(self, info: DatasetInfo) -> Path | None:
        """Resolve the absolute path to a dataset on disk.

        Returns ``None`` if no root is configured.
        """
        if self._root is None:
            return None
        return self._root / info.relative_path

    def is_available(self, info: DatasetInfo) -> bool:
        """Check if a dataset directory exists and contains files."""
        path = self.resolve_path(info)
        if path is None or not path.is_dir():
            return False
        return any(
            p.name != ".gitkeep"
            for p in path.iterdir()
            if p.is_file()
        )

    def available(self) -> tuple[DatasetInfo, ...]:
        """Return only datasets that are downloaded and available on disk."""
        return tuple(d for d in _CATALOG if self.is_available(d))

    def status(self) -> dict[str, bool]:
        """Return slug → is_available mapping for all datasets."""
        return {d.slug: self.is_available(d) for d in _CATALOG}
