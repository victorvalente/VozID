"""Embedding and cosine comparison visualisation components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

if TYPE_CHECKING:
    from vozid.core.biometrics import VoiceEmbedding


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_embedding_comparison(
    ref_emb: VoiceEmbedding,
    probe_emb: VoiceEmbedding,
    ref_label: str = "Reference",
    probe_label: str = "Probe",
    max_dims: int = 64,
) -> None:
    """Render a visual comparison of two embedding vectors.

    Top subplot: overlaid bar charts of the first ``max_dims`` dimensions.
    Bottom subplot: absolute element-wise difference.
    """
    ref_vec = ref_emb.vector[:max_dims]
    probe_vec = probe_emb.vector[:max_dims]
    diff = np.abs(ref_vec - probe_vec)
    dims = np.arange(len(ref_vec))
    bar_width = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)

    # Top: overlaid embeddings
    ax1.bar(
        dims - bar_width / 2, ref_vec, bar_width,
        alpha=0.7, color="#2980b9", label=ref_label,
    )
    ax1.bar(
        dims + bar_width / 2, probe_vec, bar_width,
        alpha=0.7, color="#e74c3c", label=probe_label,
    )
    ax1.set_ylabel("Value")
    ax1.set_title(f"Embedding Vectors (first {max_dims} of {ref_emb.embedding_dim} dims)", fontsize=10)
    ax1.legend(fontsize=8, loc="upper right")
    ax1.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")

    # Bottom: absolute difference
    ax2.bar(dims, diff, color="#8e44ad", alpha=0.8)
    ax2.set_xlabel("Dimension")
    ax2.set_ylabel("|Difference|")
    ax2.set_title("Element-wise Absolute Difference", fontsize=10)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_embedding_barplot(
    embedding: VoiceEmbedding,
    title: str = "Embedding Vector",
    max_dims: int = 64,
) -> None:
    """Bar plot of a single embedding vector (truncated to ``max_dims``)."""
    vec = embedding.vector[:max_dims]
    dims = np.arange(len(vec))

    fig, ax = plt.subplots(figsize=(12, 2.5))
    ax.bar(dims, vec, color="#2980b9", alpha=0.8)
    ax.set_xlabel("Dimension")
    ax.set_ylabel("Value")
    ax.set_title(f"{title} (first {max_dims} of {embedding.embedding_dim} dims)", fontsize=10)
    ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_similarity_breakdown(
    normalised_score: float,
    raw_score: float,
    threshold: float,
) -> None:
    """Render a visual breakdown of the similarity score.

    Shows a horizontal bar on [0, 1] with the score position and a
    vertical threshold line.  Green if score >= threshold, red otherwise.
    """
    accepted = normalised_score >= threshold
    bar_color = "#27ae60" if accepted else "#e74c3c"
    decision_text = "ACCEPT" if accepted else "REJECT"

    fig, ax = plt.subplots(figsize=(10, 1.5))

    # Background track
    ax.barh(0, 1.0, height=0.5, color="#ecf0f1", edgecolor="#bdc3c7")

    # Score bar
    ax.barh(0, normalised_score, height=0.5, color=bar_color, alpha=0.85)

    # Threshold line
    ax.axvline(x=threshold, color="#2c3e50", linewidth=2, linestyle="--", label=f"Threshold ({threshold:.4f})")

    # Score label
    ax.text(
        normalised_score + 0.02, 0, f"{normalised_score:.4f}",
        va="center", fontsize=9, fontweight="bold",
        color=bar_color,
    )

    # Decision label
    ax.text(
        0.98, 0.35, decision_text,
        va="center", ha="right", fontsize=10, fontweight="bold",
        color=bar_color, transform=ax.transAxes,
    )

    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("Normalised Score [0, 1]")
    ax.set_yticks([])
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Score: {normalised_score:.4f} | Raw Cosine: {raw_score:.4f}", fontsize=10)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
