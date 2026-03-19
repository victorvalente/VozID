"""Subsystem results table renderer."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def render_subsystem_table(subsystem_results: tuple | list) -> None:
    """Render a styled dataframe from a sequence of ``SubsystemResult``."""
    if not subsystem_results:
        st.info("No subsystem results to display.")
        return

    rows: list[dict[str, Any]] = []
    for r in subsystem_results:
        rows.append(
            {
                "Subsystem": r.subsystem,
                "Status": "SKIPPED" if r.skipped else ("PASS" if r.passed else "FAIL"),
                "Confidence": f"{r.confidence:.4f}" if not r.skipped else "-",
                "Detail": str(r.detail) if r.detail else "",
                "Error": r.error or "",
            }
        )

    df = pd.DataFrame(rows)

    def _color_status(val: str) -> str:
        if val == "PASS":
            return "color: #27ae60"
        if val == "FAIL":
            return "color: #e74c3c"
        return "color: #95a5a6"

    styled = df.style.map(_color_status, subset=["Status"])
    st.dataframe(styled, use_container_width=True, hide_index=True)
