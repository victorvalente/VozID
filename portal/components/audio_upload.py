"""Reusable audio upload + player widget."""

from __future__ import annotations

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile


def render_audio_upload(
    label: str = "Upload audio file",
    key: str | None = None,
) -> tuple[bytes, UploadedFile] | None:
    """Render a file uploader for audio with an inline player.

    Returns ``(raw_bytes, uploaded_file)`` when a file is present,
    otherwise ``None``.
    """
    uploaded = st.file_uploader(
        label,
        type=["wav", "flac", "ogg", "mp3", "webm"],
        key=key,
    )
    if uploaded is None:
        return None

    raw_bytes = uploaded.getvalue()

    col1, col2 = st.columns([2, 1])
    with col1:
        st.audio(raw_bytes)
    with col2:
        st.caption(f"**{uploaded.name}**")
        st.caption(f"Size: {len(raw_bytes) / 1024:.1f} KiB")

    return raw_bytes, uploaded
