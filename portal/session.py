"""Session state helpers for the VozID Admin Portal.

All portal state lives in ``st.session_state`` — there is no database.
This module provides typed accessors and mutators so that pages don't
need to manipulate raw session-state keys directly.
"""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

# ---------------------------------------------------------------------------
# Session-state keys
# ---------------------------------------------------------------------------
_RESULTS_KEY = "test_results"
_ENROLL_EMBED_KEY = "enrollment_cache"
_ENROLL_AUDIO_KEY = "enrollment_audio_cache"
_CHALLENGE_KEY = "active_challenge"

# Lab-specific keys
_LAB_REF_PROCESSED_KEY = "lab_ref_processed"
_LAB_PROBE_PROCESSED_KEY = "lab_probe_processed"
_LAB_REF_EMBEDDING_KEY = "lab_ref_embedding"
_LAB_PROBE_EMBEDDING_KEY = "lab_probe_embedding"
_LAB_LAST_RESULT_KEY = "lab_last_result"


def init_session_state() -> None:
    """Ensure all session-state keys exist with sensible defaults."""
    if _RESULTS_KEY not in st.session_state:
        st.session_state[_RESULTS_KEY] = []
    if _ENROLL_EMBED_KEY not in st.session_state:
        st.session_state[_ENROLL_EMBED_KEY] = {}
    if _ENROLL_AUDIO_KEY not in st.session_state:
        st.session_state[_ENROLL_AUDIO_KEY] = {}
    if _CHALLENGE_KEY not in st.session_state:
        st.session_state[_CHALLENGE_KEY] = None
    for _key in (
        _LAB_REF_PROCESSED_KEY,
        _LAB_PROBE_PROCESSED_KEY,
        _LAB_REF_EMBEDDING_KEY,
        _LAB_PROBE_EMBEDDING_KEY,
        _LAB_LAST_RESULT_KEY,
    ):
        if _key not in st.session_state:
            st.session_state[_key] = None


# ---------------------------------------------------------------------------
# Test results
# ---------------------------------------------------------------------------

def append_result(result: dict) -> None:
    """Append a test-run result to the session history."""
    if "timestamp" not in result:
        result["timestamp"] = datetime.now(timezone.utc).isoformat()
    st.session_state[_RESULTS_KEY].append(result)


def get_results() -> list[dict]:
    """Return all accumulated test-run results."""
    return list(st.session_state[_RESULTS_KEY])


def clear_results() -> None:
    """Remove all test-run results."""
    st.session_state[_RESULTS_KEY] = []


# ---------------------------------------------------------------------------
# Enrollment cache
# ---------------------------------------------------------------------------

def store_enrollment(
    label: str,
    embedding: list[float],
    audio_bytes: bytes,
) -> None:
    """Cache an enrollment embedding and its raw audio."""
    st.session_state[_ENROLL_EMBED_KEY][label] = embedding
    st.session_state[_ENROLL_AUDIO_KEY][label] = audio_bytes


def get_enrollment(label: str) -> list[float] | None:
    """Retrieve a cached embedding by label, or ``None``."""
    return st.session_state[_ENROLL_EMBED_KEY].get(label)


def get_enrollment_audio(label: str) -> bytes | None:
    """Retrieve cached raw audio bytes by label, or ``None``."""
    return st.session_state[_ENROLL_AUDIO_KEY].get(label)


def list_enrollments() -> list[str]:
    """Return sorted labels of all cached enrollments."""
    return sorted(st.session_state[_ENROLL_EMBED_KEY].keys())


# ---------------------------------------------------------------------------
# Active liveness challenge
# ---------------------------------------------------------------------------

def set_active_challenge(challenge_dict: dict | None) -> None:
    """Store (or clear) the current liveness challenge."""
    st.session_state[_CHALLENGE_KEY] = challenge_dict


def get_active_challenge() -> dict | None:
    """Return the current liveness challenge, or ``None``."""
    return st.session_state[_CHALLENGE_KEY]


# ---------------------------------------------------------------------------
# Verification Lab state
# ---------------------------------------------------------------------------

def store_lab_processed(
    ref: object | None = None,
    probe: object | None = None,
) -> None:
    """Cache processed audio objects for the lab page."""
    if ref is not None:
        st.session_state[_LAB_REF_PROCESSED_KEY] = ref
    if probe is not None:
        st.session_state[_LAB_PROBE_PROCESSED_KEY] = probe


def get_lab_processed() -> tuple[object | None, object | None]:
    """Retrieve cached processed audio objects (ref, probe)."""
    return (
        st.session_state[_LAB_REF_PROCESSED_KEY],
        st.session_state[_LAB_PROBE_PROCESSED_KEY],
    )


def store_lab_embeddings(
    ref: object | None = None,
    probe: object | None = None,
) -> None:
    """Cache embedding objects for the lab page."""
    if ref is not None:
        st.session_state[_LAB_REF_EMBEDDING_KEY] = ref
    if probe is not None:
        st.session_state[_LAB_PROBE_EMBEDDING_KEY] = probe


def get_lab_embeddings() -> tuple[object | None, object | None]:
    """Retrieve cached embedding objects (ref, probe)."""
    return (
        st.session_state[_LAB_REF_EMBEDDING_KEY],
        st.session_state[_LAB_PROBE_EMBEDDING_KEY],
    )


def store_lab_result(result: dict) -> None:
    """Store the last lab verification result."""
    st.session_state[_LAB_LAST_RESULT_KEY] = result


def get_lab_result() -> dict | None:
    """Retrieve the last lab verification result."""
    return st.session_state[_LAB_LAST_RESULT_KEY]


def clear_lab_state() -> None:
    """Clear all lab-specific session state."""
    for key in (
        _LAB_REF_PROCESSED_KEY,
        _LAB_PROBE_PROCESSED_KEY,
        _LAB_REF_EMBEDDING_KEY,
        _LAB_PROBE_EMBEDDING_KEY,
        _LAB_LAST_RESULT_KEY,
    ):
        st.session_state[key] = None
