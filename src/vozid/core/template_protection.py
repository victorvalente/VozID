"""Cancelable biometric template protection via BioHashing.

This module implements a random-projection + binarisation scheme that
transforms raw speaker embeddings into irreversible binary templates.
The key properties are:

* **Cancelability** — if a template is compromised, generate a new one
  with a different user secret.  The old template becomes useless.
* **Irreversibility** — the binary template cannot be inverted to
  recover the original embedding, even with knowledge of the salt.
* **Comparison in protected domain** — enrolment and probe templates
  are compared via normalised Hamming distance, never requiring the
  original embeddings.

Protocol
--------
1. **Protect**: ``HKDF(user_secret, salt) → seed → RNG → random
   projection matrix R → p = R @ embedding → binarise → template``
2. **Verify**: Re-project the probe using the *same* secret + salt →
   compute Hamming distance → accept/reject.

The salt is stored alongside the template (it is not secret).
The user secret must be provided by the client at both enrolment
and verification time.
"""

from __future__ import annotations

import base64
import datetime
import enum
import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vozid.common.exceptions import TemplateProtectionError, TemplateVerificationError
from vozid.common.logging import get_logger

if TYPE_CHECKING:
    from config.settings import TemplateProtectionSettings
    from vozid.core.biometrics import Decision, VoiceEmbedding

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums & data containers
# ---------------------------------------------------------------------------


class TemplateVersion(enum.Enum):
    """Template format version for forward compatibility."""

    V1 = "V1"


@dataclass(frozen=True, slots=True)
class ProtectedTemplate:
    """Immutable cancelable biometric template.

    Attributes:
        template_hash: SHA-256 hex digest of the binary template bytes.
        binary_template: Packed bit array as bytes.
        projection_dim: Number of random projections used.
        salt: Random salt used for key derivation (public metadata).
        version: Template format version.
        audio_sha256: SHA-256 of the source audio (provenance).
        model_source: Model that produced the original embedding.
        created_at: ISO-8601 timestamp.
    """

    template_hash: str
    binary_template: bytes
    projection_dim: int
    salt: bytes
    version: TemplateVersion
    audio_sha256: str
    model_source: str
    created_at: str
    _metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dict (base64 for binary fields)."""
        return {
            "template_hash": self.template_hash,
            "binary_template": base64.b64encode(self.binary_template).decode(),
            "projection_dim": self.projection_dim,
            "salt": base64.b64encode(self.salt).decode(),
            "version": self.version.value,
            "audio_sha256": self.audio_sha256,
            "model_source": self.model_source,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProtectedTemplate:
        """Deserialise from a dict (as produced by ``to_dict``)."""
        try:
            return cls(
                template_hash=data["template_hash"],
                binary_template=base64.b64decode(data["binary_template"]),
                projection_dim=data["projection_dim"],
                salt=base64.b64decode(data["salt"]),
                version=TemplateVersion(data["version"]),
                audio_sha256=data["audio_sha256"],
                model_source=data["model_source"],
                created_at=data["created_at"],
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise TemplateProtectionError(
                "Failed to deserialise protected template.",
                detail=str(exc),
            ) from exc


@dataclass(frozen=True, slots=True)
class ProtectedVerificationResult:
    """Outcome of a protected-domain verification.

    Attributes:
        score: Normalised Hamming similarity [0, 1].
        decision: ACCEPT or REJECT.
        threshold: Similarity threshold applied.
        hamming_distance: Raw Hamming distance (number of differing bits).
        enrollment_template_hash: Hash of the enrollment template.
        probe_template_hash: Hash of the probe template.
    """

    score: float
    decision: Decision
    threshold: float
    hamming_distance: int
    enrollment_template_hash: str
    probe_template_hash: str
    _metadata: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core template protector
# ---------------------------------------------------------------------------


class TemplateProtector:
    """BioHash template protection engine.

    Transforms raw speaker embeddings into cancelable binary templates
    using random projection seeded by a user-supplied secret.

    Args:
        settings: Template protection configuration.
    """

    def __init__(self, settings: TemplateProtectionSettings) -> None:
        self._cfg = settings

    def protect(
        self,
        embedding: VoiceEmbedding,
        user_secret: bytes,
        salt: bytes | None = None,
    ) -> ProtectedTemplate:
        """Project an embedding into a cancelable binary template.

        Args:
            embedding: L2-normalised speaker embedding.
            user_secret: Client-provided secret for key derivation.
            salt: Optional salt; generated randomly if not provided.

        Returns:
            A ``ProtectedTemplate`` containing the binary representation.

        Raises:
            TemplateProtectionError: On any failure during protection.
        """
        try:
            if salt is None:
                import secrets as _secrets
                salt = _secrets.token_bytes(self._cfg.salt_length)

            # Step 1: Derive seed from secret + salt via HKDF-SHA256
            seed = self._derive_seed(user_secret, salt)

            # Step 2: Generate orthogonal random projection matrix
            projection_matrix = self._generate_projection_matrix(
                seed, self._cfg.projection_dim, embedding.embedding_dim,
            )

            # Step 3: Project embedding
            projected = projection_matrix @ embedding.vector

            # Step 4: Binarise (threshold at 0)
            binary_bits = (projected > 0).astype(np.uint8)
            binary_bytes = np.packbits(binary_bits).tobytes()

            # Step 5: Hash the binary template
            template_hash = hashlib.sha256(binary_bytes).hexdigest()

            logger.info(
                "template_protection.protect",
                projection_dim=self._cfg.projection_dim,
                template_hash=template_hash,
                audio_sha256=embedding.sha256_hex,
            )

            return ProtectedTemplate(
                template_hash=template_hash,
                binary_template=binary_bytes,
                projection_dim=self._cfg.projection_dim,
                salt=salt,
                version=TemplateVersion.V1,
                audio_sha256=embedding.sha256_hex,
                model_source=embedding.model_source,
                created_at=datetime.datetime.now(datetime.UTC).isoformat(),
            )

        except TemplateProtectionError:
            raise
        except Exception as exc:
            raise TemplateProtectionError(
                "Template protection failed.",
                detail=str(exc),
            ) from exc

    def verify_protected(
        self,
        enrollment: ProtectedTemplate,
        probe: ProtectedTemplate,
    ) -> ProtectedVerificationResult:
        """Compare two protected templates in the binary domain.

        Args:
            enrollment: The protected enrolment template.
            probe: The protected probe template.

        Returns:
            A ``ProtectedVerificationResult`` with the Hamming-based score.

        Raises:
            TemplateVerificationError: On dimension mismatch or other failure.
        """
        from vozid.core.biometrics import Decision

        if enrollment.projection_dim != probe.projection_dim:
            raise TemplateVerificationError(
                f"Projection dimension mismatch: "
                f"{enrollment.projection_dim} vs {probe.projection_dim}.",
            )

        # Unpack bits and compute Hamming distance
        enrollment_bits = np.unpackbits(
            np.frombuffer(enrollment.binary_template, dtype=np.uint8),
        )
        probe_bits = np.unpackbits(
            np.frombuffer(probe.binary_template, dtype=np.uint8),
        )

        # Trim to actual projection_dim (packbits may pad)
        total_bits = enrollment.projection_dim
        enrollment_bits = enrollment_bits[:total_bits]
        probe_bits = probe_bits[:total_bits]

        hamming_distance = int(np.sum(enrollment_bits != probe_bits))
        score = 1.0 - (hamming_distance / total_bits)

        decision = Decision.ACCEPT if score >= self._cfg.similarity_threshold else Decision.REJECT

        logger.info(
            "template_protection.verify",
            score=round(score, 4),
            hamming_distance=hamming_distance,
            total_bits=total_bits,
            decision=decision.value,
        )

        return ProtectedVerificationResult(
            score=round(score, 6),
            decision=decision,
            threshold=self._cfg.similarity_threshold,
            hamming_distance=hamming_distance,
            enrollment_template_hash=enrollment.template_hash,
            probe_template_hash=probe.template_hash,
        )

    @staticmethod
    def _derive_seed(user_secret: bytes, salt: bytes) -> bytes:
        """Derive a deterministic seed via HKDF-SHA256.

        Args:
            user_secret: Client-provided secret.
            salt: Public random salt.

        Returns:
            64-byte deterministic seed.
        """
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=64,
            salt=salt,
            info=b"vozid-biohash-v1",
        )
        return hkdf.derive(user_secret)

    @staticmethod
    def _generate_projection_matrix(
        seed: bytes,
        projection_dim: int,
        embedding_dim: int,
    ) -> np.ndarray:
        """Generate a random projection matrix.

        When ``projection_dim <= embedding_dim``, uses QR decomposition
        for orthonormal rows (better distance preservation).  When
        ``projection_dim > embedding_dim``, uses row-normalised Gaussian
        random matrix so all ``projection_dim`` rows are independent.

        Args:
            seed: Deterministic seed for the RNG.
            projection_dim: Number of output dimensions.
            embedding_dim: Number of input dimensions.

        Returns:
            Matrix of shape ``(projection_dim, embedding_dim)``.
        """
        seed_int = int.from_bytes(seed[:8], byteorder="big")
        rng = np.random.default_rng(seed_int)

        random_matrix = rng.standard_normal((projection_dim, embedding_dim)).astype(
            np.float32,
        )

        if projection_dim <= embedding_dim:
            # QR gives orthonormal rows
            q, _ = np.linalg.qr(random_matrix.T)
            projection = q.T[:projection_dim]
        else:
            # Row-normalise for consistent scale
            norms = np.linalg.norm(random_matrix, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            projection = random_matrix / norms

        return projection.astype(np.float32)
