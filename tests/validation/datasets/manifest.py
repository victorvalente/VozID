"""Dataset provenance tracking.

Every dataset used in model validation must have a manifest that records
its origin, license, version, and integrity checksum.  This ensures
reproducibility and legal compliance.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Immutable record of a dataset's provenance.

    Tracks everything needed to reproduce and audit the evaluation:
    where the data came from, what license governs it, and a
    cryptographic checksum of the original archive.
    """

    name: str
    version: str
    license: str
    license_url: str
    source_url: str
    citation: str
    description: str
    download_sha256: str
    num_speakers: int
    num_utterances: int
    sample_rate: int
    audio_format: str
    downloaded_at: str | None = None
    local_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialise to a JSON-compatible dictionary."""
        return asdict(self)

    def save(self, path: Path) -> None:
        """Write the manifest as indented JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> DatasetManifest:
        """Read a manifest from a JSON file."""
        data = json.loads(path.read_text())
        return cls(**data)
