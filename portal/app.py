"""VozID Admin Portal — main entry point.

Run with::

    PYTHONPATH=src:. streamlit run portal/app.py --server.port 8501
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # Must be set before any pyplot import — prevents macOS GUI hang

import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration (must be the VERY FIRST Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VozID Admin Portal",
    page_icon="\U0001f50a",  # speaker icon
    layout="wide",
)

# ---------------------------------------------------------------------------
# Imports that may touch Streamlit internals — AFTER set_page_config
# ---------------------------------------------------------------------------
from portal.services import get_services
from portal.session import init_session_state
from portal.views import test_runner, dashboard, health_config, verification_lab

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
init_session_state()
services = get_services()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
PAGE_MODULES = {
    "Test Runner": test_runner,
    "Results Dashboard": dashboard,
    "Health & Config": health_config,
    "Verification Lab": verification_lab,
}

with st.sidebar:
    st.title("VozID")
    st.caption("Admin Portal v0.1")
    st.divider()
    selected = st.radio("Navigation", list(PAGE_MODULES.keys()), label_visibility="collapsed")

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------
page_mod = PAGE_MODULES[selected]

try:
    page_mod.render(services)
except Exception as exc:
    import traceback

    st.error(f"Page '{selected}' failed to render: {exc}")
    st.code(traceback.format_exc(), language="text")
