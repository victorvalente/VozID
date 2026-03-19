"""Dataset browser component — select audio files from Voice_DataBases."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from vozid.api.dependencies import ServiceContainer

_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def _get_dataset_root() -> Path | None:
    """Resolve the Voice_DataBases root directory."""
    env_root = os.environ.get("VOZID_DATASET_ROOT_DIR")
    if env_root:
        p = Path(env_root)
        if p.is_dir():
            return p

    # Auto-detect: sibling directory to VozID project
    project_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        project_root.parent / "Voice_DataBases",
        project_root / "Voice_DataBases",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _discover_speakers(dataset_path: Path) -> dict[str, list[Path]]:
    """Walk a dataset directory and group audio files by speaker/subfolder."""
    speakers: dict[str, list[Path]] = {}

    if not dataset_path.is_dir():
        return speakers

    # LibriSpeech nested layout: LibriSpeech/<subset>/<speaker>/<chapter>/<file>
    ls_root = dataset_path / "LibriSpeech"
    if ls_root.is_dir():
        for subset_dir in sorted(ls_root.iterdir()):
            if not subset_dir.is_dir():
                continue
            for speaker_dir in sorted(subset_dir.iterdir()):
                if not speaker_dir.is_dir():
                    continue
                spk_id = speaker_dir.name
                files = []
                for f in sorted(speaker_dir.rglob("*")):
                    if f.is_file() and f.suffix.lower() in _AUDIO_EXTENSIONS:
                        files.append(f)
                if files:
                    speakers[spk_id] = files
        return speakers

    # Flat speaker layout: <speaker_id>/<audio_files>
    for sub in sorted(dataset_path.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        files = []
        for f in sorted(sub.rglob("*")):
            if f.is_file() and f.suffix.lower() in _AUDIO_EXTENSIONS:
                files.append(f)
        if files:
            speakers[sub.name] = files

    # Fallback: all audio files in root (no speaker grouping)
    if not speakers:
        all_files = sorted(
            f for f in dataset_path.rglob("*")
            if f.is_file() and f.suffix.lower() in _AUDIO_EXTENSIONS
        )
        if all_files:
            speakers["(ungrouped)"] = all_files

    return speakers


def _list_datasets(root: Path) -> dict[str, Path]:
    """List all available datasets (non-empty directories) under root."""
    datasets: dict[str, Path] = {}
    categories = ["speaker_verification", "anti_spoofing", "speech_recognition"]

    for category in categories:
        cat_dir = root / category
        if not cat_dir.is_dir():
            continue
        for ds_dir in sorted(cat_dir.iterdir()):
            if not ds_dir.is_dir() or ds_dir.name.startswith("."):
                continue
            # Check if it has any audio files (not just .gitkeep)
            has_audio = any(
                f.suffix.lower() in _AUDIO_EXTENSIONS
                for f in ds_dir.rglob("*")
                if f.is_file()
            )
            if has_audio:
                display_name = f"{category}/{ds_dir.name}"
                datasets[display_name] = ds_dir

    return datasets


def render_dataset_browser(
    label: str = "Select audio from dataset",
    key_prefix: str = "ds",
) -> tuple[bytes, str] | None:
    """Render a dataset browser widget.

    Returns ``(audio_bytes, display_label)`` when a file is selected,
    or ``None`` if no dataset is available or no file is selected.
    """
    root = _get_dataset_root()
    if root is None:
        st.warning(
            "No Voice_DataBases folder found. "
            "Set `VOZID_DATASET_ROOT_DIR` or place Voice_DataBases next to VozID."
        )
        return None

    datasets = _list_datasets(root)
    if not datasets:
        st.info(f"No datasets with audio files found in `{root}`.")
        return None

    st.caption(f"Voice_DataBases: `{root}`")

    # Dataset selector
    selected_ds = st.selectbox(
        "Dataset",
        list(datasets.keys()),
        key=f"{key_prefix}_dataset",
    )
    ds_path = datasets[selected_ds]

    # Discover speakers
    speakers = _discover_speakers(ds_path)
    if not speakers:
        st.warning("No audio files found in this dataset.")
        return None

    # Speaker selector
    speaker_ids = list(speakers.keys())
    selected_speaker = st.selectbox(
        "Speaker",
        speaker_ids,
        key=f"{key_prefix}_speaker",
    )

    # File selector
    files = speakers[selected_speaker]
    file_labels = [f.name for f in files]
    selected_idx = st.selectbox(
        "Audio file",
        range(len(file_labels)),
        format_func=lambda i: file_labels[i],
        key=f"{key_prefix}_file",
    )

    selected_file = files[selected_idx]
    audio_bytes = selected_file.read_bytes()

    # Audio player
    st.audio(audio_bytes)
    st.caption(
        f"**{selected_file.name}** | "
        f"Speaker: {selected_speaker} | "
        f"Size: {len(audio_bytes) / 1024:.1f} KiB"
    )

    display = f"{selected_speaker}/{selected_file.name}"
    return audio_bytes, display
