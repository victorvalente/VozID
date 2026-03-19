"""External dataset discovery and loading for training and evaluation.

Provides a registry of supported datasets from the Voice_DataBases folder
and utilities to iterate over audio files with metadata.
"""

from vozid.datasets.catalog import DatasetCatalog, DatasetInfo
from vozid.datasets.loader import DatasetLoader

__all__ = [
    "DatasetCatalog",
    "DatasetInfo",
    "DatasetLoader",
]
