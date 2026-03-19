"""Chain-of-custody — hashing, digital signatures, and audit receipts.

This module provides the cryptographic backbone that makes VozID
verification outcomes **legally defensible**.  Every significant event
(enrolment, verification, liveness check) can be sealed into a signed
``AuditReceipt`` that third parties can independently verify with only the
public key.

Design principles
-----------------
* **Algorithm agility** — supports ECDSA (P-256 / secp256r1) *and*
  RSA-PSS (2048-bit minimum).  The signing algorithm is a configuration
  knob, not hard-coded.
* **Key-material flexibility** — private and public keys can be supplied
  as raw PEM strings (for vault / secret-manager injection) *or* as
  file-system paths.  In-memory key-pair generation is also exposed for
  tests and ephemeral environments.
* **Deterministic canonicalisation** — the receipt payload is serialised
  with sorted keys and no whitespace (RFC 8785-inspired) before hashing,
  so the same logical receipt always produces the same digest.
* **No disk writes** — all operations work on ``bytes`` / strings in
  memory (LGPD/GDPR).

Typical usage::

    from config.settings import SecuritySettings
    from vozid.core.security import IntegrityManager

    mgr = IntegrityManager(SecuritySettings())

    # One-time: generate a key-pair (or load from vault)
    private_pem, public_pem = mgr.generate_key_pair()
    mgr.load_private_key(private_pem)
    mgr.load_public_key(public_pem)

    # Build a signed audit receipt
    receipt = mgr.build_audit_receipt(
        audio_sha256="abc123...",
        event="VERIFY",
        evidence={"score": 0.87, "decision": "ACCEPT"},
    )

    # Later — anyone with the public key can verify
    assert mgr.verify_audit_receipt(receipt) is True
"""

from __future__ import annotations

import datetime
import enum
import hashlib
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, utils

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ec import (
        EllipticCurvePrivateKey,
        EllipticCurvePublicKey,
    )
    from cryptography.hazmat.primitives.asymmetric.rsa import (
        RSAPrivateKey,
        RSAPublicKey,
    )

    from config.settings import SecuritySettings

from vozid.common.exceptions import IntegrityError, SigningError
from vozid.common.logging import get_logger

logger = get_logger(__name__)

# Type alias for the union of supported key types.
PrivateKey = ec.EllipticCurvePrivateKey | rsa.RSAPrivateKey
PublicKey = ec.EllipticCurvePublicKey | rsa.RSAPublicKey


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SigningAlgorithm(enum.Enum):
    """Supported asymmetric-signature algorithms."""

    ECDSA_P256 = "ECDSA_P256"
    RSA_PSS_2048 = "RSA_PSS_2048"


# ---------------------------------------------------------------------------
# Public data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AuditReceipt:
    """Immutable, signed record of a VozID event.

    Attributes:
        receipt_id: UUID-v4 unique identifier.
        version: Schema version (e.g. ``"1.0"``).
        issuer: Name of the issuing system (e.g. ``"VozID"``).
        issued_at: ISO-8601 UTC timestamp.
        event: Event type (``"ENROLL"``, ``"VERIFY"``, ``"LIVENESS"``, etc.).
        audio_sha256: SHA-256 hex digest of the original audio bytes.
        evidence: Arbitrary event-specific data (scores, decisions, etc.).
        payload_canonical: Deterministic JSON string of the receipt body
            (everything above).  This is the exact bytes that were signed.
        payload_hash: SHA-256 hex digest of ``payload_canonical``.
        signature_b64: Base-64 encoded digital signature over
            ``payload_hash``, or ``None`` if no signing key was available.
        algorithm: The ``SigningAlgorithm`` used (or ``None``).
    """

    receipt_id: str
    version: str
    issuer: str
    issued_at: str
    event: str
    audio_sha256: str
    evidence: dict[str, Any]
    payload_canonical: str
    payload_hash: str
    signature_b64: str | None
    algorithm: SigningAlgorithm | None
    _metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the receipt to a JSON-friendly dict."""
        return {
            "receipt_id": self.receipt_id,
            "version": self.version,
            "issuer": self.issuer,
            "issued_at": self.issued_at,
            "event": self.event,
            "audio_sha256": self.audio_sha256,
            "evidence": self.evidence,
            "payload_hash": self.payload_hash,
            "signature_b64": self.signature_b64,
            "algorithm": self.algorithm.value if self.algorithm else None,
        }

    def to_json(self) -> str:
        """Serialise the receipt to a compact JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)


# ---------------------------------------------------------------------------
# Core manager
# ---------------------------------------------------------------------------


class IntegrityManager:
    """Cryptographic hashing, signing, and audit-receipt generation.

    Manages private/public key material and provides a high-level API for
    building and verifying tamper-proof audit receipts.

    The manager can operate in **unsigned mode** (no keys loaded) — in that
    case receipts are still generated with full hashing but without a
    digital signature.  This is useful for development and environments
    where PKI is handled externally.

    Args:
        settings: Frozen security configuration.
    """

    _VALID_ALGORITHMS = frozenset(a.value for a in SigningAlgorithm)

    def __init__(self, settings: SecuritySettings) -> None:
        self._cfg = settings
        self._algorithm = self._resolve_algorithm(settings.signing_algorithm)
        self._private_key: PrivateKey | None = None
        self._public_key: PublicKey | None = None
        self._auto_load_keys()

    # ------------------------------------------------------------------
    # Public API — Key management
    # ------------------------------------------------------------------

    def load_private_key(self, pem_data: str | bytes) -> None:
        """Load a PEM-encoded private key into memory.

        Args:
            pem_data: PEM string or bytes (ECDSA or RSA).

        Raises:
            SigningError: If the PEM cannot be parsed or the key type
                does not match the configured algorithm.
        """
        if isinstance(pem_data, str):
            pem_data = pem_data.encode()

        try:
            key = serialization.load_pem_private_key(pem_data, password=None)
        except Exception as exc:
            raise SigningError(
                "Failed to load private key from PEM.",
                detail=str(exc),
            ) from exc

        self._validate_key_type(key, "private")
        self._private_key = key  # type: ignore[assignment]

        logger.info(
            "security.private_key.loaded",
            algorithm=self._algorithm.value,
        )

    def load_public_key(self, pem_data: str | bytes) -> None:
        """Load a PEM-encoded public key into memory.

        Args:
            pem_data: PEM string or bytes (ECDSA or RSA).

        Raises:
            IntegrityError: If the PEM cannot be parsed or the key type
                does not match the configured algorithm.
        """
        if isinstance(pem_data, str):
            pem_data = pem_data.encode()

        try:
            key = serialization.load_pem_public_key(pem_data)
        except Exception as exc:
            raise IntegrityError(
                "Failed to load public key from PEM.",
                detail=str(exc),
            ) from exc

        self._validate_key_type(key, "public")
        self._public_key = key  # type: ignore[assignment]

        logger.info(
            "security.public_key.loaded",
            algorithm=self._algorithm.value,
        )

    def generate_key_pair(self) -> tuple[bytes, bytes]:
        """Generate a fresh key pair suitable for the configured algorithm.

        Returns:
            Tuple of ``(private_pem, public_pem)`` as bytes.

        Raises:
            SigningError: If key generation fails.
        """
        try:
            if self._algorithm is SigningAlgorithm.ECDSA_P256:
                private_key = ec.generate_private_key(ec.SECP256R1())
            else:
                private_key = rsa.generate_private_key(
                    public_exponent=65537,
                    key_size=2048,
                )
        except Exception as exc:
            raise SigningError(
                "Key-pair generation failed.",
                detail=str(exc),
            ) from exc

        private_pem = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        public_pem = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )

        logger.info(
            "security.keypair.generated",
            algorithm=self._algorithm.value,
        )

        return private_pem, public_pem

    @property
    def can_sign(self) -> bool:
        """Return ``True`` if a private key is loaded."""
        return self._private_key is not None

    @property
    def can_verify(self) -> bool:
        """Return ``True`` if a public key is loaded."""
        return self._public_key is not None

    # ------------------------------------------------------------------
    # Public API — Hashing
    # ------------------------------------------------------------------

    def hash_bytes(self, data: bytes) -> str:
        """Compute a hex digest of arbitrary bytes using the configured algorithm.

        Args:
            data: Raw bytes to hash.

        Returns:
            Lowercase hex digest string.
        """
        h = hashlib.new(self._cfg.hash_algorithm)
        h.update(data)
        return h.hexdigest()

    # ------------------------------------------------------------------
    # Public API — Signing / Verification (low-level)
    # ------------------------------------------------------------------

    def sign(self, payload: bytes) -> bytes:
        """Sign a byte payload with the loaded private key.

        Args:
            payload: The data to sign.

        Returns:
            Raw signature bytes (DER-encoded for ECDSA, raw for RSA-PSS).

        Raises:
            SigningError: If no private key is loaded or signing fails.
        """
        if self._private_key is None:
            raise SigningError("No private key loaded. Call load_private_key() first.")

        try:
            if self._algorithm is SigningAlgorithm.ECDSA_P256:
                return self._sign_ecdsa(self._private_key, payload)  # type: ignore[arg-type]
            else:
                return self._sign_rsa(self._private_key, payload)  # type: ignore[arg-type]
        except SigningError:
            raise
        except Exception as exc:
            raise SigningError(
                "Digital signature generation failed.",
                detail=str(exc),
            ) from exc

    def verify_signature(self, payload: bytes, signature: bytes) -> bool:
        """Verify a signature against a byte payload.

        Args:
            payload: The original data that was signed.
            signature: The signature to verify.

        Returns:
            ``True`` if the signature is valid; ``False`` otherwise.

        Raises:
            IntegrityError: If no public key is loaded.
        """
        if self._public_key is None:
            raise IntegrityError("No public key loaded. Call load_public_key() first.")

        try:
            if self._algorithm is SigningAlgorithm.ECDSA_P256:
                self._verify_ecdsa(self._public_key, payload, signature)  # type: ignore[arg-type]
            else:
                self._verify_rsa(self._public_key, payload, signature)  # type: ignore[arg-type]
            return True
        except InvalidSignature:
            return False
        except IntegrityError:
            raise
        except Exception as exc:
            raise IntegrityError(
                "Signature verification failed unexpectedly.",
                detail=str(exc),
            ) from exc

    # ------------------------------------------------------------------
    # Public API — Audit receipts
    # ------------------------------------------------------------------

    def build_audit_receipt(
        self,
        *,
        audio_sha256: str,
        event: str,
        evidence: dict[str, Any] | None = None,
    ) -> AuditReceipt:
        """Build (and optionally sign) an audit receipt.

        The receipt captures all evidence from a single event into a
        tamper-proof document.  If a private key is loaded, the payload
        hash is digitally signed.

        Args:
            audio_sha256: SHA-256 hex digest of the original audio.
            event: Event label (e.g. ``"ENROLL"``, ``"VERIFY"``).
            evidence: Arbitrary key-value pairs to include in the receipt
                (scores, decisions, hashes, etc.).

        Returns:
            An ``AuditReceipt`` with a deterministic payload hash and
            (optionally) a digital signature.
        """
        receipt_id = str(uuid.uuid4())
        issued_at = datetime.datetime.now(datetime.UTC).isoformat()
        evidence = evidence or {}

        payload_body = {
            "receipt_id": receipt_id,
            "version": self._cfg.receipt_version,
            "issuer": self._cfg.receipt_issuer,
            "issued_at": issued_at,
            "event": event,
            "audio_sha256": audio_sha256,
            "evidence": evidence,
        }

        payload_canonical = self._canonicalise(payload_body)
        payload_hash = hashlib.sha256(payload_canonical.encode()).hexdigest()

        signature_b64: str | None = None
        algorithm: SigningAlgorithm | None = None

        if self._private_key is not None:
            import base64

            raw_signature = self.sign(payload_hash.encode())
            signature_b64 = base64.b64encode(raw_signature).decode()
            algorithm = self._algorithm

        logger.info(
            "security.receipt.built",
            receipt_id=receipt_id,
            event_type=event,
            audio_sha256=audio_sha256,
            signed=signature_b64 is not None,
        )

        return AuditReceipt(
            receipt_id=receipt_id,
            version=self._cfg.receipt_version,
            issuer=self._cfg.receipt_issuer,
            issued_at=issued_at,
            event=event,
            audio_sha256=audio_sha256,
            evidence=evidence,
            payload_canonical=payload_canonical,
            payload_hash=payload_hash,
            signature_b64=signature_b64,
            algorithm=algorithm,
        )

    def verify_audit_receipt(self, receipt: AuditReceipt) -> bool:
        """Verify the integrity and authenticity of an audit receipt.

        Checks:
        1. The ``payload_hash`` matches a fresh SHA-256 of the canonical
           payload (data integrity).
        2. If a signature is present and a public key is loaded, the
           signature is cryptographically valid (authenticity).

        Args:
            receipt: The receipt to verify.

        Returns:
            ``True`` if all checks pass.

        Raises:
            IntegrityError: If the payload hash does not match (tampering)
                or if a signature is present but no public key is loaded.
        """
        # Step 1: Verify payload hash (data integrity)
        expected_hash = hashlib.sha256(
            receipt.payload_canonical.encode()
        ).hexdigest()

        if not _constant_time_compare(expected_hash, receipt.payload_hash):
            raise IntegrityError(
                "Audit receipt payload hash mismatch — data has been tampered with.",
                detail=f"receipt_id={receipt.receipt_id}",
            )

        # Step 2: Verify signature (authenticity), if present
        if receipt.signature_b64 is not None:
            import base64

            raw_signature = base64.b64decode(receipt.signature_b64)
            is_valid = self.verify_signature(
                receipt.payload_hash.encode(),
                raw_signature,
            )

            if not is_valid:
                logger.warning(
                    "security.receipt.signature_invalid",
                    receipt_id=receipt.receipt_id,
                )
                return False

        logger.info(
            "security.receipt.verified",
            receipt_id=receipt.receipt_id,
        )

        return True

    # ------------------------------------------------------------------
    # Private — Algorithm dispatch
    # ------------------------------------------------------------------

    @classmethod
    def _resolve_algorithm(cls, value: str) -> SigningAlgorithm:
        """Parse and validate the signing algorithm string."""
        if value not in cls._VALID_ALGORITHMS:
            raise ValueError(
                f"signing_algorithm must be one of {cls._VALID_ALGORITHMS}, "
                f"got '{value}'"
            )
        return SigningAlgorithm(value)

    def _validate_key_type(self, key: object, role: str) -> None:
        """Ensure the loaded key matches the configured algorithm.

        Raises:
            SigningError | IntegrityError: On mismatch.
        """
        if self._algorithm is SigningAlgorithm.ECDSA_P256:
            expected = (ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey)
        else:
            expected = (rsa.RSAPrivateKey, rsa.RSAPublicKey)  # type: ignore[assignment]

        if not isinstance(key, expected):
            error_cls = SigningError if role == "private" else IntegrityError
            raise error_cls(
                f"Key type mismatch: expected {self._algorithm.value}-compatible "
                f"{role} key, got {type(key).__name__}.",
            )

    # ------------------------------------------------------------------
    # Private — ECDSA operations
    # ------------------------------------------------------------------

    @staticmethod
    def _sign_ecdsa(
        private_key: EllipticCurvePrivateKey,
        data: bytes,
    ) -> bytes:
        """Sign with ECDSA P-256 + SHA-256."""
        return private_key.sign(
            data,
            ec.ECDSA(hashes.SHA256()),
        )

    @staticmethod
    def _verify_ecdsa(
        public_key: EllipticCurvePublicKey,
        data: bytes,
        signature: bytes,
    ) -> None:
        """Verify an ECDSA P-256 + SHA-256 signature.

        Raises ``InvalidSignature`` on failure.
        """
        public_key.verify(
            signature,
            data,
            ec.ECDSA(hashes.SHA256()),
        )

    # ------------------------------------------------------------------
    # Private — RSA-PSS operations
    # ------------------------------------------------------------------

    @staticmethod
    def _sign_rsa(
        private_key: RSAPrivateKey,
        data: bytes,
    ) -> bytes:
        """Sign with RSA-PSS + SHA-256."""
        return private_key.sign(
            data,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH,
            ),
            hashes.SHA256(),
        )

    @staticmethod
    def _verify_rsa(
        public_key: RSAPublicKey,
        data: bytes,
        signature: bytes,
    ) -> None:
        """Verify an RSA-PSS + SHA-256 signature.

        Raises ``InvalidSignature`` on failure.
        """
        public_key.verify(
            signature,
            data,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH,
            ),
            hashes.SHA256(),
        )

    # ------------------------------------------------------------------
    # Private — Key auto-loading from settings
    # ------------------------------------------------------------------

    def _auto_load_keys(self) -> None:
        """Attempt to load keys from settings on construction.

        Tries PEM-string fields first; falls back to file paths.  Logs
        warnings instead of raising so the manager can still operate in
        unsigned mode if keys are absent.
        """
        # Private key
        if self._cfg.private_key_pem:
            try:
                self.load_private_key(self._cfg.private_key_pem)
            except SigningError:
                logger.warning("security.auto_load.private_key_pem_failed")
        elif self._cfg.private_key_path:
            self._load_key_from_file(
                self._cfg.private_key_path, self.load_private_key, "private",
            )

        # Public key
        if self._cfg.public_key_pem:
            try:
                self.load_public_key(self._cfg.public_key_pem)
            except IntegrityError:
                logger.warning("security.auto_load.public_key_pem_failed")
        elif self._cfg.public_key_path:
            self._load_key_from_file(
                self._cfg.public_key_path, self.load_public_key, "public",
            )

    @staticmethod
    def _load_key_from_file(
        path: str,
        loader: Any,
        role: str,
    ) -> None:
        """Read a PEM file and pass its contents to the given loader."""
        key_path = Path(path)
        if not key_path.is_file():
            logger.warning(
                f"security.auto_load.{role}_key_file_missing",
                path=path,
            )
            return

        try:
            pem_data = key_path.read_bytes()
            loader(pem_data)
        except Exception:  # noqa: BLE001
            logger.warning(
                f"security.auto_load.{role}_key_file_failed",
                path=path,
            )

    # ------------------------------------------------------------------
    # Private — Serialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _canonicalise(payload: dict[str, Any]) -> str:
        """Produce a deterministic JSON string for a payload dict.

        Uses sorted keys and minimal separators (no whitespace) so the
        same logical payload always hashes identically.
        """
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _constant_time_compare(a: str, b: str) -> bool:
    """Constant-time string comparison to prevent timing side-channels."""
    import hmac as _hmac

    return _hmac.compare_digest(a.encode(), b.encode())
