"""Central registry of validation datasets.

Provides a single entry point for discovering, downloading, and
checking the status of all datasets used by the model validation suite.

Supports both built-in cached datasets (downloaded to ~/.cache/vozid)
and external datasets from the Voice_DataBases folder.

Usage as a CLI::

    # Download all registered datasets
    python -m tests.validation.datasets.registry --download

    # Check which datasets are already cached
    python -m tests.validation.datasets.registry --status

    # Also check external Voice_DataBases datasets
    python -m tests.validation.datasets.registry --status --external
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import TYPE_CHECKING

from tests.validation.datasets.librispeech import LibriSpeechTestClean

if TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# Registry (built-in cached datasets)
# ---------------------------------------------------------------------------

_DATASETS: dict[str, type] = {
    "librispeech-test-clean": LibriSpeechTestClean,
}


def get_dataset(name: str, cache_dir: Path | None = None) -> LibriSpeechTestClean:
    """Retrieve a dataset manager by name.

    Raises:
        KeyError: If the dataset name is not registered.
    """
    if name not in _DATASETS:
        available = ", ".join(sorted(_DATASETS))
        raise KeyError(
            f"Unknown dataset '{name}'. Available: {available}"
        )
    cls = _DATASETS[name]
    return cls(cache_dir=cache_dir) if cache_dir else cls()


def list_datasets() -> list[str]:
    """Return the names of all registered datasets."""
    return sorted(_DATASETS)


def status() -> dict[str, bool]:
    """Check which datasets are already downloaded and cached.

    Returns:
        Mapping of dataset name → is_available boolean.
    """
    return {name: get_dataset(name).is_available for name in sorted(_DATASETS)}


def external_status() -> dict[str, bool]:
    """Check availability of external Voice_DataBases datasets.

    Reads ``VOZID_DATASET_ROOT_DIR`` to locate the external folder.

    Returns:
        Mapping of dataset slug → is_available boolean, or empty dict
        if no external root is configured.
    """
    root_dir = os.environ.get("VOZID_DATASET_ROOT_DIR")
    if not root_dir:
        return {}

    from config.settings import DatasetSettings
    from vozid.datasets.catalog import DatasetCatalog

    settings = DatasetSettings(root_dir=root_dir)
    catalog = DatasetCatalog(settings)
    return catalog.status()


def download_all() -> None:
    """Download all registered datasets that are not yet cached."""
    for name in sorted(_DATASETS):
        ds = get_dataset(name)
        if ds.is_available:
            print(f"[{name}] Already available.")
        else:
            print(f"[{name}] Downloading ...")
            ds.download()
            print(f"[{name}] Done.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Manage validation datasets for VozID model testing.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download all registered datasets (skips already-cached ones).",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print availability status of each dataset.",
    )
    parser.add_argument(
        "--external",
        action="store_true",
        help="Also check external Voice_DataBases datasets (requires VOZID_DATASET_ROOT_DIR).",
    )
    args = parser.parse_args()

    if not args.download and not args.status:
        parser.print_help()
        sys.exit(1)

    if args.status:
        print("\nBuilt-in datasets (cached):")
        for name, available in status().items():
            mark = "OK" if available else "MISSING"
            print(f"  [{mark:>7s}]  {name}")

        if args.external:
            ext = external_status()
            if ext:
                print("\nExternal datasets (Voice_DataBases):")
                for name, available in sorted(ext.items()):
                    mark = "OK" if available else "MISSING"
                    print(f"  [{mark:>7s}]  {name}")
            else:
                print(
                    "\nNo external datasets configured. "
                    "Set VOZID_DATASET_ROOT_DIR to enable."
                )

    if args.download:
        download_all()


if __name__ == "__main__":
    _main()
