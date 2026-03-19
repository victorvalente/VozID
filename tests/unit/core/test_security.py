"""Unit tests for vozid.core.security — IntegrityManager."""

from __future__ import annotations

import hashlib
import json

import pytest

from config.settings import SecuritySettings
from vozid.common.exceptions import IntegrityError, SigningError
from vozid.core.security import (
    AuditReceipt,
    IntegrityManager,
    SigningAlgorithm,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def manager(security_settings: SecuritySettings) -> IntegrityManager:
    """Unsigned IntegrityManager (no keys loaded)."""
    return IntegrityManager(security_settings)


@pytest.fixture()
def ecdsa_signed_manager() -> IntegrityManager:
    """IntegrityManager with an ECDSA key pair loaded."""
    mgr = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
    private_pem, public_pem = mgr.generate_key_pair()
    mgr.load_private_key(private_pem)
    mgr.load_public_key(public_pem)
    return mgr


@pytest.fixture()
def rsa_signed_manager() -> IntegrityManager:
    """IntegrityManager with an RSA key pair loaded."""
    mgr = IntegrityManager(SecuritySettings(signing_algorithm="RSA_PSS_2048"))
    private_pem, public_pem = mgr.generate_key_pair()
    mgr.load_private_key(private_pem)
    mgr.load_public_key(public_pem)
    return mgr


# ---------------------------------------------------------------------------
# hash_bytes
# ---------------------------------------------------------------------------


class TestHashBytes:
    """Tests for the hash_bytes method."""

    def test_sha256_known_value(self, manager: IntegrityManager) -> None:
        data = b"vozid test"
        expected = hashlib.sha256(data).hexdigest()
        assert manager.hash_bytes(data) == expected

    def test_empty_bytes(self, manager: IntegrityManager) -> None:
        expected = hashlib.sha256(b"").hexdigest()
        assert manager.hash_bytes(b"") == expected

    def test_deterministic(self, manager: IntegrityManager) -> None:
        data = b"consistency check"
        assert manager.hash_bytes(data) == manager.hash_bytes(data)


# ---------------------------------------------------------------------------
# Key generation
# ---------------------------------------------------------------------------


class TestKeyGeneration:
    """Tests for asymmetric key-pair generation."""

    def test_ecdsa_key_pair(self) -> None:
        mgr = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
        private_pem, public_pem = mgr.generate_key_pair()
        assert b"BEGIN PRIVATE KEY" in private_pem
        assert b"BEGIN PUBLIC KEY" in public_pem

    def test_rsa_key_pair(self) -> None:
        mgr = IntegrityManager(SecuritySettings(signing_algorithm="RSA_PSS_2048"))
        private_pem, public_pem = mgr.generate_key_pair()
        assert b"BEGIN PRIVATE KEY" in private_pem
        assert b"BEGIN PUBLIC KEY" in public_pem


# ---------------------------------------------------------------------------
# Key loading
# ---------------------------------------------------------------------------


class TestKeyLoading:
    """Tests for loading keys from PEM data."""

    def test_load_private_key(self) -> None:
        mgr = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
        private_pem, _ = mgr.generate_key_pair()
        mgr.load_private_key(private_pem)
        assert mgr.can_sign is True

    def test_load_public_key(self) -> None:
        mgr = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
        _, public_pem = mgr.generate_key_pair()
        mgr.load_public_key(public_pem)
        assert mgr.can_verify is True

    def test_load_private_key_from_string(self) -> None:
        mgr = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
        private_pem, _ = mgr.generate_key_pair()
        mgr.load_private_key(private_pem.decode())  # str instead of bytes
        assert mgr.can_sign is True

    def test_invalid_pem_raises(self, manager: IntegrityManager) -> None:
        with pytest.raises(SigningError, match="Failed to load private key"):
            manager.load_private_key(b"not a real pem")

    def test_invalid_public_pem_raises(self, manager: IntegrityManager) -> None:
        with pytest.raises(IntegrityError, match="Failed to load public key"):
            manager.load_public_key(b"not a real pem")

    def test_key_type_mismatch_raises(self) -> None:
        ecdsa_mgr = IntegrityManager(
            SecuritySettings(signing_algorithm="ECDSA_P256"),
        )
        rsa_mgr = IntegrityManager(
            SecuritySettings(signing_algorithm="RSA_PSS_2048"),
        )
        rsa_private, _ = rsa_mgr.generate_key_pair()
        with pytest.raises(SigningError, match="mismatch"):
            ecdsa_mgr.load_private_key(rsa_private)

    def test_no_keys_initially(self, manager: IntegrityManager) -> None:
        assert manager.can_sign is False
        assert manager.can_verify is False


# ---------------------------------------------------------------------------
# Sign & verify (ECDSA)
# ---------------------------------------------------------------------------


class TestEcdsaSignVerify:
    """Tests for ECDSA P-256 signing and verification."""

    def test_roundtrip(self, ecdsa_signed_manager: IntegrityManager) -> None:
        payload = b"hello world"
        signature = ecdsa_signed_manager.sign(payload)
        assert ecdsa_signed_manager.verify_signature(payload, signature) is True

    def test_tampered_payload_fails(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        signature = ecdsa_signed_manager.sign(b"original")
        assert (
            ecdsa_signed_manager.verify_signature(b"tampered", signature) is False
        )

    def test_different_signatures_for_different_payloads(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        sig_a = ecdsa_signed_manager.sign(b"payload_a")
        sig_b = ecdsa_signed_manager.sign(b"payload_b")
        assert sig_a != sig_b


# ---------------------------------------------------------------------------
# Sign & verify (RSA-PSS)
# ---------------------------------------------------------------------------


class TestRsaSignVerify:
    """Tests for RSA-PSS signing and verification."""

    def test_roundtrip(self, rsa_signed_manager: IntegrityManager) -> None:
        payload = b"hello rsa"
        signature = rsa_signed_manager.sign(payload)
        assert rsa_signed_manager.verify_signature(payload, signature) is True

    def test_tampered_payload_fails(
        self, rsa_signed_manager: IntegrityManager,
    ) -> None:
        signature = rsa_signed_manager.sign(b"original")
        assert rsa_signed_manager.verify_signature(b"tampered", signature) is False


# ---------------------------------------------------------------------------
# Sign / verify edge cases
# ---------------------------------------------------------------------------


class TestSignVerifyEdgeCases:
    """Tests for error paths in sign and verify."""

    def test_sign_without_private_key_raises(
        self, manager: IntegrityManager,
    ) -> None:
        with pytest.raises(SigningError, match="No private key"):
            manager.sign(b"data")

    def test_verify_without_public_key_raises(
        self, manager: IntegrityManager,
    ) -> None:
        with pytest.raises(IntegrityError, match="No public key"):
            manager.verify_signature(b"data", b"sig")


# ---------------------------------------------------------------------------
# Audit receipts — unsigned mode
# ---------------------------------------------------------------------------


class TestUnsignedAuditReceipt:
    """Tests for receipt building without a signing key."""

    def test_basic_fields(self, manager: IntegrityManager) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc123",
            event="ENROLL",
            evidence={"score": 0.9},
        )
        assert isinstance(receipt, AuditReceipt)
        assert receipt.event == "ENROLL"
        assert receipt.audio_sha256 == "abc123"
        assert receipt.evidence == {"score": 0.9}
        assert receipt.signature_b64 is None
        assert receipt.algorithm is None

    def test_receipt_id_is_uuid(self, manager: IntegrityManager) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        assert len(receipt.receipt_id) == 36  # UUID-4 format

    def test_payload_hash_is_sha256(self, manager: IntegrityManager) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        assert len(receipt.payload_hash) == 64

    def test_payload_hash_matches_canonical(
        self, manager: IntegrityManager,
    ) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        expected = hashlib.sha256(receipt.payload_canonical.encode()).hexdigest()
        assert receipt.payload_hash == expected

    def test_unsigned_receipt_passes_verification(
        self, manager: IntegrityManager,
    ) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        assert manager.verify_audit_receipt(receipt) is True

    def test_default_evidence_is_empty_dict(
        self, manager: IntegrityManager,
    ) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        assert receipt.evidence == {}


# ---------------------------------------------------------------------------
# Audit receipts — signed mode
# ---------------------------------------------------------------------------


class TestSignedAuditReceipt:
    """Tests for receipt building with a signing key."""

    def test_receipt_has_signature(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        receipt = ecdsa_signed_manager.build_audit_receipt(
            audio_sha256="def456",
            event="VERIFY",
            evidence={"decision": "ACCEPT"},
        )
        assert receipt.signature_b64 is not None
        assert receipt.algorithm is SigningAlgorithm.ECDSA_P256

    def test_signed_receipt_passes_verification(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        receipt = ecdsa_signed_manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        assert ecdsa_signed_manager.verify_audit_receipt(receipt) is True

    def test_rsa_signed_receipt(
        self, rsa_signed_manager: IntegrityManager,
    ) -> None:
        receipt = rsa_signed_manager.build_audit_receipt(
            audio_sha256="rsa_test", event="VERIFY",
        )
        assert receipt.signature_b64 is not None
        assert receipt.algorithm is SigningAlgorithm.RSA_PSS_2048
        assert rsa_signed_manager.verify_audit_receipt(receipt) is True


# ---------------------------------------------------------------------------
# Audit receipt — tamper detection
# ---------------------------------------------------------------------------


class TestAuditReceiptTamperDetection:
    """Tests for detecting tampered receipts."""

    def test_tampered_payload_hash_raises(
        self, manager: IntegrityManager,
    ) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        tampered = AuditReceipt(
            receipt_id=receipt.receipt_id,
            version=receipt.version,
            issuer=receipt.issuer,
            issued_at=receipt.issued_at,
            event=receipt.event,
            audio_sha256=receipt.audio_sha256,
            evidence=receipt.evidence,
            payload_canonical=receipt.payload_canonical,
            payload_hash="0" * 64,  # tampered
            signature_b64=receipt.signature_b64,
            algorithm=receipt.algorithm,
        )
        with pytest.raises(IntegrityError, match="tampered"):
            manager.verify_audit_receipt(tampered)

    def test_tampered_signed_receipt_fails(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        receipt = ecdsa_signed_manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        tampered = AuditReceipt(
            receipt_id=receipt.receipt_id,
            version=receipt.version,
            issuer=receipt.issuer,
            issued_at=receipt.issued_at,
            event=receipt.event,
            audio_sha256=receipt.audio_sha256,
            evidence=receipt.evidence,
            payload_canonical=receipt.payload_canonical,
            payload_hash=receipt.payload_hash,
            signature_b64="dGFtcGVyZWQ=",  # tampered base64
            algorithm=receipt.algorithm,
        )
        assert (
            ecdsa_signed_manager.verify_audit_receipt(tampered) is False
        )


# ---------------------------------------------------------------------------
# Receipt serialisation
# ---------------------------------------------------------------------------


class TestReceiptSerialisation:
    """Tests for to_dict and to_json."""

    def test_to_dict(self, manager: IntegrityManager) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        d = receipt.to_dict()
        assert isinstance(d, dict)
        assert d["event"] == "TEST"
        assert d["audio_sha256"] == "abc"
        assert "payload_canonical" not in d  # Not exposed in the dict

    def test_to_json_is_valid(self, manager: IntegrityManager) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        j = receipt.to_json()
        parsed = json.loads(j)
        assert parsed["event"] == "TEST"

    def test_to_json_is_deterministic(
        self, manager: IntegrityManager,
    ) -> None:
        receipt = manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        assert receipt.to_json() == receipt.to_json()


# ---------------------------------------------------------------------------
# Canonicalisation
# ---------------------------------------------------------------------------


class TestCanonicalisation:
    """Tests for deterministic JSON serialisation."""

    def test_sorted_keys(self) -> None:
        result = IntegrityManager._canonicalise({"b": 1, "a": 2})
        assert result == '{"a":2,"b":1}'

    def test_no_whitespace(self) -> None:
        result = IntegrityManager._canonicalise({"key": "value"})
        assert " " not in result

    def test_deterministic(self) -> None:
        payload = {"z": 1, "a": "hello", "m": [1, 2, 3]}
        r1 = IntegrityManager._canonicalise(payload)
        r2 = IntegrityManager._canonicalise(payload)
        assert r1 == r2


# ---------------------------------------------------------------------------
# Algorithm validation
# ---------------------------------------------------------------------------


class TestAlgorithmValidation:
    """Tests for signing algorithm resolution."""

    def test_invalid_algorithm_raises(self) -> None:
        with pytest.raises(ValueError, match="signing_algorithm"):
            IntegrityManager(SecuritySettings(signing_algorithm="INVALID"))

    def test_ecdsa_algorithm_resolved(self) -> None:
        mgr = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
        assert mgr._algorithm is SigningAlgorithm.ECDSA_P256

    def test_rsa_algorithm_resolved(self) -> None:
        mgr = IntegrityManager(SecuritySettings(signing_algorithm="RSA_PSS_2048"))
        assert mgr._algorithm is SigningAlgorithm.RSA_PSS_2048


# ---------------------------------------------------------------------------
# Receipt payload integrity — verify canonical JSON contents
# ---------------------------------------------------------------------------


class TestReceiptPayloadIntegrity:
    """Verify the canonical payload contains all expected fields.

    If the receipt builder accidentally dropped a field from the canonical
    JSON, the hash/signature would still "work" but the receipt would be
    incomplete — these tests catch that.
    """

    def test_canonical_payload_contains_all_required_fields(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        receipt = ecdsa_signed_manager.build_audit_receipt(
            audio_sha256="test_hash_abc",
            event="VERIFY",
            evidence={"score": 0.95, "decision": "ACCEPT"},
        )
        canonical = json.loads(receipt.payload_canonical)
        # Every required field must be present in the canonical payload
        assert canonical["receipt_id"] == receipt.receipt_id
        assert canonical["event"] == "VERIFY"
        assert canonical["audio_sha256"] == "test_hash_abc"
        assert canonical["evidence"]["score"] == 0.95
        assert canonical["evidence"]["decision"] == "ACCEPT"
        assert "issued_at" in canonical
        assert "version" in canonical
        assert "issuer" in canonical
        assert len(canonical) == 7  # exactly 7 fields, no more, no less

    def test_payload_hash_is_sha256_of_canonical(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        """Guard: hash must be computed from the canonical string, not raw dict."""
        receipt = ecdsa_signed_manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        recomputed = hashlib.sha256(receipt.payload_canonical.encode()).hexdigest()
        assert receipt.payload_hash == recomputed

    def test_signature_covers_payload_hash(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        """Guard: the signature must sign the payload_hash, not the raw payload."""
        import base64

        receipt = ecdsa_signed_manager.build_audit_receipt(
            audio_sha256="abc", event="TEST",
        )
        raw_sig = base64.b64decode(receipt.signature_b64)
        # Verify with the payload_hash as the signed data
        assert ecdsa_signed_manager.verify_signature(
            receipt.payload_hash.encode(), raw_sig,
        ) is True
        # Verify that the canonical payload was NOT the signed data
        assert ecdsa_signed_manager.verify_signature(
            receipt.payload_canonical.encode(), raw_sig,
        ) is False


# ---------------------------------------------------------------------------
# Cross-key and tampered-evidence tests
# ---------------------------------------------------------------------------


class TestCrossKeyVerification:
    """Security guard: signing with one key and verifying with another must fail."""

    def test_different_ecdsa_key_pair_fails_verification(self) -> None:
        signer = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
        priv1, _pub1 = signer.generate_key_pair()
        signer.load_private_key(priv1)

        verifier = IntegrityManager(SecuritySettings(signing_algorithm="ECDSA_P256"))
        _priv2, pub2 = verifier.generate_key_pair()
        verifier.load_public_key(pub2)

        receipt = signer.build_audit_receipt(
            audio_sha256="cross_key_test", event="VERIFY",
        )
        # Different public key → signature invalid
        assert verifier.verify_audit_receipt(receipt) is False

    def test_different_rsa_key_pair_fails_verification(self) -> None:
        signer = IntegrityManager(SecuritySettings(signing_algorithm="RSA_PSS_2048"))
        priv1, _pub1 = signer.generate_key_pair()
        signer.load_private_key(priv1)

        verifier = IntegrityManager(SecuritySettings(signing_algorithm="RSA_PSS_2048"))
        _priv2, pub2 = verifier.generate_key_pair()
        verifier.load_public_key(pub2)

        receipt = signer.build_audit_receipt(
            audio_sha256="rsa_cross_key", event="VERIFY",
        )
        assert verifier.verify_audit_receipt(receipt) is False


class TestTamperedEvidence:
    """Verify that modifying receipt evidence after signing is detected.

    This simulates an attacker who recomputes the payload hash after
    tampering, but cannot forge a valid signature.
    """

    def test_recomputed_hash_still_detected(
        self, ecdsa_signed_manager: IntegrityManager,
    ) -> None:
        """Attacker changes evidence, recomputes hash → signature mismatch."""
        receipt = ecdsa_signed_manager.build_audit_receipt(
            audio_sha256="abc", event="VERIFY",
            evidence={"score": 0.95, "decision": "ACCEPT"},
        )

        # Tamper: change the score and recompute everything except the signature
        canonical = json.loads(receipt.payload_canonical)
        canonical["evidence"]["score"] = 0.10
        tampered_canonical = json.dumps(
            canonical, separators=(",", ":"), sort_keys=True,
        )
        tampered_hash = hashlib.sha256(tampered_canonical.encode()).hexdigest()

        tampered = AuditReceipt(
            receipt_id=receipt.receipt_id,
            version=receipt.version,
            issuer=receipt.issuer,
            issued_at=receipt.issued_at,
            event=receipt.event,
            audio_sha256=receipt.audio_sha256,
            evidence={"score": 0.10, "decision": "ACCEPT"},
            payload_canonical=tampered_canonical,
            payload_hash=tampered_hash,
            signature_b64=receipt.signature_b64,  # original signature
            algorithm=receipt.algorithm,
        )
        # Hash matches the tampered payload, but signature doesn't match
        assert ecdsa_signed_manager.verify_audit_receipt(tampered) is False
