"""Voice biometrics — embedding extraction and similarity scoring.

This module wraps the ECAPA-TDNN speaker-verification model (via SpeechBrain)
to extract fixed-length x-vector embeddings from speech waveforms and to
compare pairs of embeddings with cosine similarity.

Design principles
-----------------
* **Lazy loading** — the neural network is downloaded / loaded on the first
  call to :pymeth:`extract_embedding` (or via an explicit :pymeth:`load_model`
  call).  This keeps application start-up fast and avoids GPU memory allocation
  until the model is actually needed.
* **Thread-safe inference** — all forward passes run under ``torch.no_grad()``
  with no mutable shared state.  Multiple FastAPI workers can share a single
  ``SpeakerEncoder`` instance.
* **Normalised embeddings** — every embedding is L2-normalised before it leaves
  this module.  This guarantees that cosine similarity degenerates to a simple
  dot product and that stored vectors are directly comparable regardless of when
  they were produced.
* **Score calibration** — raw cosine similarity lives on [-1, 1]; the module
  maps it linearly to [0, 1] so downstream consumers (API, audit logs) always
  work with intuitive *"higher is more similar"* scores.

Typical usage::

    from config.settings import BiometricsSettings
    from vozid.core.biometrics import SpeakerEncoder

    encoder = SpeakerEncoder(BiometricsSettings())

    emb_enroll = encoder.extract_embedding(processed_audio_enroll)
    emb_probe  = encoder.extract_embedding(processed_audio_probe)
    result     = encoder.verify(emb_enroll, emb_probe)

    print(result.score, result.decision)  # 0.873, Decision.ACCEPT
"""

from __future__ import annotations

import enum
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from config.settings import BiometricsSettings
    from vozid.core.dsp import ProcessedAudio

from vozid.common.exceptions import EmbeddingExtractionError, ScoringError
from vozid.common.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Decision(enum.Enum):
    """Binary verification outcome."""

    ACCEPT = "ACCEPT"
    REJECT = "REJECT"


# ---------------------------------------------------------------------------
# Public data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VoiceEmbedding:
    """Immutable container for an L2-normalised speaker embedding.

    Attributes:
        vector: 1-D float32 numpy array of shape ``(embedding_dim,)``.
            Always L2-normalised (unit-length).
        embedding_dim: Dimensionality (e.g. 192 for ECAPA-TDNN).
        model_source: Identifier of the model that produced this vector,
            for provenance tracking.
        sha256_hex: SHA-256 hex digest of the source audio, linking this
            embedding back to the forensic chain of custody.
    """

    vector: np.ndarray
    embedding_dim: int
    model_source: str
    sha256_hex: str
    _metadata: dict[str, object] = field(default_factory=dict)

    def to_list(self) -> list[float]:
        """Serialise the vector to a plain Python list (JSON-friendly)."""
        return self.vector.tolist()


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Immutable outcome of a 1:1 speaker verification comparison.

    Attributes:
        score: Normalised cosine-similarity score on [0, 1].
            0 = maximally dissimilar, 1 = identical.
        raw_score: Raw cosine similarity on [-1, 1] before normalisation.
        decision: ``ACCEPT`` or ``REJECT`` based on the configured threshold.
        threshold: The decision threshold that was applied.
        enrollment_sha256: Audio hash of the enrolment sample.
        probe_sha256: Audio hash of the probe (verification) sample.
    """

    score: float
    raw_score: float
    decision: Decision
    threshold: float
    enrollment_sha256: str
    probe_sha256: str
    _metadata: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core encoder
# ---------------------------------------------------------------------------


class SpeakerEncoder:
    """ECAPA-TDNN speaker encoder with cosine-similarity verification.

    Wraps SpeechBrain's pre-trained ``EncoderClassifier`` and exposes a
    minimal, security-oriented API: *extract* an embedding, *compare* two
    embeddings, or do both in a single *verify* call.

    The model is loaded lazily on first use.  Call :pymeth:`load_model`
    explicitly if you need to fail-fast at start-up (e.g. in a health-check).

    Args:
        settings: Frozen biometrics configuration.
    """

    def __init__(self, settings: BiometricsSettings) -> None:
        self._cfg = settings
        self._model: _EncoderClassifierProtocol | None = None
        self._model_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Eagerly download (if needed) and load the ECAPA-TDNN model.

        This is idempotent — calling it multiple times is a no-op after the
        first successful load.

        Raises:
            EmbeddingExtractionError: If the model cannot be loaded.
        """
        self._ensure_model()

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` if the model is currently in memory."""
        return self._model is not None

    def extract_embedding(self, audio: ProcessedAudio) -> VoiceEmbedding:
        """Extract an L2-normalised x-vector from pre-processed audio.

        Args:
            audio: Output of ``AudioProcessor.process()``.  The module uses
                ``audio.signal`` (mono float32 waveform at 16 kHz).

        Returns:
            A ``VoiceEmbedding`` with a unit-length vector and provenance
            metadata.

        Raises:
            EmbeddingExtractionError: If the forward pass fails or the
                output shape is unexpected.
        """
        model = self._ensure_model()
        waveform = self._prepare_tensor(audio.signal)

        logger.info(
            "biometrics.extract.start",
            sha256=audio.sha256_hex,
            waveform_samples=waveform.shape[-1],
        )

        raw_embedding = self._forward(model, waveform)
        normalised = self._l2_normalise(raw_embedding)
        vector = normalised.squeeze().cpu().numpy().astype(np.float32)

        if vector.shape != (self._cfg.embedding_dim,):
            raise EmbeddingExtractionError(
                f"Unexpected embedding shape {vector.shape}, "
                f"expected ({self._cfg.embedding_dim},).",
                detail=f"sha256={audio.sha256_hex}",
            )

        logger.info(
            "biometrics.extract.done",
            sha256=audio.sha256_hex,
            embedding_dim=vector.shape[0],
            l2_norm=float(np.linalg.norm(vector)),
        )

        return VoiceEmbedding(
            vector=vector,
            embedding_dim=self._cfg.embedding_dim,
            model_source=self._cfg.model_source,
            sha256_hex=audio.sha256_hex,
        )

    def compute_similarity(
        self,
        embedding_a: VoiceEmbedding,
        embedding_b: VoiceEmbedding,
    ) -> tuple[float, float]:
        """Compute cosine similarity between two embeddings.

        Both embeddings are expected to be L2-normalised (as produced by
        :pymeth:`extract_embedding`), so cosine similarity reduces to a
        dot product.

        Args:
            embedding_a: First embedding (typically the enrolment).
            embedding_b: Second embedding (typically the probe).

        Returns:
            Tuple of ``(normalised_score, raw_score)`` where
            ``normalised_score`` is on [0, 1] and ``raw_score`` is on [-1, 1].

        Raises:
            ScoringError: If dimensions mismatch or vectors are degenerate.
        """
        self._validate_embedding_pair(embedding_a, embedding_b)

        vec_a = torch.from_numpy(embedding_a.vector).unsqueeze(0)
        vec_b = torch.from_numpy(embedding_b.vector).unsqueeze(0)

        raw_score = float(F.cosine_similarity(vec_a, vec_b, dim=1).item())
        normalised = self._normalise_score(raw_score)
        normalised = round(normalised, self._cfg.score_precision)

        return normalised, raw_score

    def verify(
        self,
        enrollment: VoiceEmbedding,
        probe: VoiceEmbedding,
    ) -> VerificationResult:
        """Perform 1:1 speaker verification.

        Compares two embeddings and produces a binary ACCEPT / REJECT
        decision based on the configured similarity threshold.

        Args:
            enrollment: The reference embedding from the enrolment phase.
            probe: The embedding from the current verification attempt.

        Returns:
            A ``VerificationResult`` with the score, decision, and
            provenance metadata.

        Raises:
            ScoringError: If the comparison fails.
        """
        score, raw_score = self.compute_similarity(enrollment, probe)
        decision = (
            Decision.ACCEPT
            if score >= self._cfg.similarity_threshold
            else Decision.REJECT
        )

        logger.info(
            "biometrics.verify",
            score=score,
            raw_score=round(raw_score, self._cfg.score_precision),
            decision=decision.value,
            threshold=self._cfg.similarity_threshold,
            enrollment_sha256=enrollment.sha256_hex,
            probe_sha256=probe.sha256_hex,
        )

        return VerificationResult(
            score=score,
            raw_score=raw_score,
            decision=decision,
            threshold=self._cfg.similarity_threshold,
            enrollment_sha256=enrollment.sha256_hex,
            probe_sha256=probe.sha256_hex,
        )

    # ------------------------------------------------------------------
    # Private implementation
    # ------------------------------------------------------------------

    def _ensure_model(self) -> _EncoderClassifierProtocol:
        """Thread-safe lazy loading with double-checked locking.

        Returns:
            The loaded SpeechBrain ``EncoderClassifier`` instance.

        Raises:
            EmbeddingExtractionError: If loading fails.
        """
        if self._model is not None:
            return self._model

        with self._model_lock:
            # Re-check after acquiring the lock (another thread may have loaded).
            if self._model is not None:
                return self._model

            logger.info(
                "biometrics.model.loading",
                source=self._cfg.model_source,
                cache_dir=self._cfg.model_cache_dir,
                device=self._cfg.run_device,
            )

            try:
                from speechbrain.inference.speaker import EncoderClassifier

                model = EncoderClassifier.from_hparams(
                    source=self._cfg.model_source,
                    savedir=self._cfg.model_cache_dir,
                    run_opts={"device": self._cfg.run_device},
                )
            except Exception as exc:
                raise EmbeddingExtractionError(
                    f"Failed to load ECAPA-TDNN model from '{self._cfg.model_source}'.",
                    detail=str(exc),
                ) from exc

            self._model = model
            logger.info("biometrics.model.loaded", source=self._cfg.model_source)
            return self._model

    @staticmethod
    def _prepare_tensor(signal: np.ndarray) -> torch.Tensor:
        """Convert a float32 numpy waveform to a batched torch tensor.

        Args:
            signal: 1-D float32 array of shape ``(samples,)``.

        Returns:
            ``torch.Tensor`` of shape ``(1, samples)`` — single-item batch.
        """
        return torch.from_numpy(signal).unsqueeze(0)

    @staticmethod
    def _forward(
        model: _EncoderClassifierProtocol,
        waveform: torch.Tensor,
    ) -> torch.Tensor:
        """Run the encoder forward pass under ``torch.no_grad()``.

        Args:
            model: The loaded SpeechBrain EncoderClassifier.
            waveform: Batched tensor of shape ``(batch, samples)``.

        Returns:
            Raw embedding tensor of shape ``(batch, 1, embedding_dim)``.

        Raises:
            EmbeddingExtractionError: On any forward-pass failure.
        """
        try:
            with torch.no_grad():
                embedding = model.encode_batch(waveform)
        except Exception as exc:
            raise EmbeddingExtractionError(
                "ECAPA-TDNN forward pass failed.",
                detail=str(exc),
            ) from exc

        return embedding

    @staticmethod
    def _l2_normalise(embedding: torch.Tensor) -> torch.Tensor:
        """L2-normalise an embedding tensor along the last dimension.

        After normalisation, ``||v||₂ == 1``, so cosine similarity between
        two normalised vectors is equivalent to their dot product.
        """
        return F.normalize(embedding, p=2, dim=-1)

    @staticmethod
    def _normalise_score(raw_cosine: float) -> float:
        """Map raw cosine similarity from [-1, 1] to [0, 1].

        The mapping is a simple linear rescaling::

            score = (raw + 1) / 2

        This makes the threshold semantics more intuitive for operators:
        0.0 = maximally different, 1.0 = identical.
        """
        return (raw_cosine + 1.0) / 2.0

    @staticmethod
    def _validate_embedding_pair(
        a: VoiceEmbedding,
        b: VoiceEmbedding,
    ) -> None:
        """Ensure two embeddings are comparable.

        Raises:
            ScoringError: On dimension mismatch or zero-length vectors.
        """
        if a.embedding_dim != b.embedding_dim:
            raise ScoringError(
                f"Embedding dimension mismatch: {a.embedding_dim} vs {b.embedding_dim}.",
            )

        if a.vector.shape[0] == 0 or b.vector.shape[0] == 0:
            raise ScoringError("Cannot score zero-length embedding vectors.")

        # Guard against degenerate (all-zero) vectors that survived normalisation.
        if np.allclose(a.vector, 0) or np.allclose(b.vector, 0):
            raise ScoringError(
                "Degenerate (all-zero) embedding detected. "
                "This usually indicates a failed extraction.",
            )


# ---------------------------------------------------------------------------
# Type stub for SpeechBrain's EncoderClassifier (avoids hard import at
# module-load time while still giving IDE/type-checker guidance).
# ---------------------------------------------------------------------------

class _EncoderClassifierProtocol:
    """Structural-typing protocol for SpeechBrain's EncoderClassifier.

    This is intentionally *not* a ``typing.Protocol`` because we only use
    it for internal type annotations — the real class is imported lazily
    inside ``_ensure_model``.
    """

    def encode_batch(self, wavs: torch.Tensor, **kwargs: object) -> torch.Tensor: ...

    @classmethod
    def from_hparams(
        cls,
        source: str,
        savedir: str,
        run_opts: dict[str, object] | None = None,
        **kwargs: object,
    ) -> _EncoderClassifierProtocol: ...
