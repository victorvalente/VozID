"""Service bootstrap for the VozID Admin Portal.

Creates a single ``ServiceContainer`` per Streamlit server process using
``@st.cache_resource`` so that ML models are loaded once and reused
across reruns and sessions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Path setup — allow imports from src/ and project root (for config/)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"

for _p in (_SRC_DIR, _PROJECT_ROOT):
    _p_str = str(_p)
    if _p_str not in sys.path:
        sys.path.insert(0, _p_str)


@st.cache_resource(show_spinner="Loading VozID services...")
def get_services():
    """Build and cache the shared ``ServiceContainer``.

    The container is created once per Streamlit server process and
    survives reruns.  Heavy ML models (ECAPA-TDNN, Whisper) are loaded
    eagerly inside the constructor.
    """
    from config.settings import get_settings
    from vozid.api.dependencies import ServiceContainer

    return ServiceContainer(get_settings())
