"""Score / threshold metric display."""

from __future__ import annotations

import streamlit as st


def render_score_gauge(
    score: float,
    threshold: float,
    raw_score: float | None = None,
) -> None:
    """Render a trio of ``st.metric`` cards showing score, threshold, and delta."""
    delta = score - threshold
    cols = st.columns(3)
    cols[0].metric(
        "Score",
        f"{score:.4f}",
        delta=f"{delta:+.4f} vs threshold",
        delta_color="normal",
    )
    cols[1].metric("Threshold", f"{threshold:.4f}")
    if raw_score is not None:
        cols[2].metric("Raw Cosine", f"{raw_score:.4f}")
