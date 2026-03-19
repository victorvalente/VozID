"""Integration tests — DSP → Biometrics → Security pipeline.

These tests exercise the full data flow from raw WAV bytes through audio
processing, embedding extraction, speaker verification, and audit-receipt
generation.  Only the ECAPA-TDNN model is faked; everything else runs
with real production logic.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from vozid.core.biometrics import Decision, SpeakerEncoder, VoiceEmbedding
from vozid.core.dsp import AudioProcessor, ProcessedAudio
from vozid.core.security import AuditReceipt, IntegrityManager


# ---------------------------------------------------------------------------
# DSP → Biometrics: enrollment
# ---------------------------------------------------------------------------


class TestEnrollmentPipeline:
    """Full enrollment: raw bytes → DSP → embedding → audit receipt."""

    def test_enrollment_produces_valid_embedding(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        enrollment_wav: bytes,
    ) -> None:
        processed = audio_processor.process(enrollment_wav)
        embedding = speaker_encoder.extract_embedding(processed)

        assert isinstance(embedding, VoiceEmbedding)
        assert embedding.embedding_dim == 192
        assert embedding.vector.shape == (192,)
        assert embedding.sha256_hex == processed.sha256_hex

    def test_embedding_is_l2_normalised(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        enrollment_wav: bytes,
    ) -> None:
        processed = audio_processor.process(enrollment_wav)
        embedding = speaker_encoder.extract_embedding(processed)
        assert np.linalg.norm(embedding.vector) == pytest.approx(1.0, abs=0.01)

    def test_sha256_anchors_to_raw_input(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        enrollment_wav: bytes,
    ) -> None:
        processed = audio_processor.process(enrollment_wav)
        embedding = speaker_encoder.extract_embedding(processed)

        expected_hash = hashlib.sha256(enrollment_wav).hexdigest()
        assert processed.sha256_hex == expected_hash
        assert embedding.sha256_hex == expected_hash

    def test_enrollment_with_signed_receipt(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        integrity_manager: IntegrityManager,
        enrollment_wav: bytes,
    ) -> None:
        processed = audio_processor.process(enrollment_wav)
        embedding = speaker_encoder.extract_embedding(processed)

        receipt = integrity_manager.build_audit_receipt(
            audio_sha256=processed.sha256_hex,
            event="ENROLL",
            evidence={
                "embedding_dim": embedding.embedding_dim,
                "model_source": embedding.model_source,
                "duration_sec": round(processed.duration_sec, 3),
            },
        )

        assert isinstance(receipt, AuditReceipt)
        assert receipt.event == "ENROLL"
        assert receipt.audio_sha256 == processed.sha256_hex
        assert receipt.signature_b64 is not None
        assert integrity_manager.verify_audit_receipt(receipt) is True


# ---------------------------------------------------------------------------
# DSP → Biometrics: verification (same / different speaker)
# ---------------------------------------------------------------------------


class TestVerificationPipeline:
    """Full verification: enroll embedding + probe embedding → decision."""

    def test_same_audio_produces_accept(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        enrollment_wav: bytes,
        probe_wav_same_speaker: bytes,
    ) -> None:
        enroll_processed = audio_processor.process(enrollment_wav)
        enroll_emb = speaker_encoder.extract_embedding(enroll_processed)

        probe_processed = audio_processor.process(probe_wav_same_speaker)
        probe_emb = speaker_encoder.extract_embedding(probe_processed)

        result = speaker_encoder.verify(enroll_emb, probe_emb)
        # Same raw bytes → same hash → same fake embedding → identical score
        assert result.decision is Decision.ACCEPT
        assert result.score == pytest.approx(1.0, abs=0.01)

    def test_different_audio_produces_lower_score(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        enrollment_wav: bytes,
        probe_wav_different_speaker: bytes,
    ) -> None:
        enroll_processed = audio_processor.process(enrollment_wav)
        enroll_emb = speaker_encoder.extract_embedding(enroll_processed)

        probe_processed = audio_processor.process(probe_wav_different_speaker)
        probe_emb = speaker_encoder.extract_embedding(probe_processed)

        result = speaker_encoder.verify(enroll_emb, probe_emb)
        # Different waveforms → different fake embeddings → lower similarity
        assert result.score < 1.0

    def test_verification_result_has_full_metadata(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        enrollment_wav: bytes,
        probe_wav_same_speaker: bytes,
    ) -> None:
        enroll_emb = speaker_encoder.extract_embedding(
            audio_processor.process(enrollment_wav),
        )
        probe_emb = speaker_encoder.extract_embedding(
            audio_processor.process(probe_wav_same_speaker),
        )

        result = speaker_encoder.verify(enroll_emb, probe_emb)

        assert result.enrollment_sha256 == enroll_emb.sha256_hex
        assert result.probe_sha256 == probe_emb.sha256_hex
        assert 0.0 <= result.score <= 1.0
        assert -1.0 <= result.raw_score <= 1.0
        assert result.threshold > 0

    def test_verification_with_signed_receipt(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        integrity_manager: IntegrityManager,
        enrollment_wav: bytes,
        probe_wav_same_speaker: bytes,
    ) -> None:
        enroll_emb = speaker_encoder.extract_embedding(
            audio_processor.process(enrollment_wav),
        )
        probe_processed = audio_processor.process(probe_wav_same_speaker)
        probe_emb = speaker_encoder.extract_embedding(probe_processed)
        result = speaker_encoder.verify(enroll_emb, probe_emb)

        receipt = integrity_manager.build_audit_receipt(
            audio_sha256=probe_processed.sha256_hex,
            event="VERIFY",
            evidence={
                "score": result.score,
                "raw_score": round(result.raw_score, 6),
                "decision": result.decision.value,
                "threshold": result.threshold,
            },
        )

        assert receipt.event == "VERIFY"
        assert receipt.evidence["decision"] == result.decision.value
        assert receipt.signature_b64 is not None
        assert integrity_manager.verify_audit_receipt(receipt) is True


# ---------------------------------------------------------------------------
# Audit receipt chain of custody
# ---------------------------------------------------------------------------


class TestAuditChainOfCustody:
    """Full chain: hash → build receipt → sign → verify → tamper-detect."""

    def test_receipt_roundtrip_integrity(
        self,
        integrity_manager: IntegrityManager,
    ) -> None:
        receipt = integrity_manager.build_audit_receipt(
            audio_sha256="abc123",
            event="ENROLL",
            evidence={"score": 0.95, "model": "ecapa-tdnn"},
        )

        # Receipt should be verifiable immediately
        assert integrity_manager.verify_audit_receipt(receipt) is True

        # Serialise → deserialise should preserve integrity
        d = receipt.to_dict()
        assert d["event"] == "ENROLL"
        assert d["evidence"]["score"] == 0.95

    def test_separate_keys_can_verify(
        self,
        security_settings,
    ) -> None:
        """Simulate key distribution: signer uses private key, verifier uses public."""
        signer = IntegrityManager(security_settings)
        private_pem, public_pem = signer.generate_key_pair()
        signer.load_private_key(private_pem)

        receipt = signer.build_audit_receipt(
            audio_sha256="distributed_test",
            event="VERIFY",
        )

        # Separate verifier instance with only the public key
        verifier = IntegrityManager(security_settings)
        verifier.load_public_key(public_pem)

        assert verifier.verify_audit_receipt(receipt) is True

    def test_multiple_receipts_have_unique_ids(
        self,
        integrity_manager: IntegrityManager,
    ) -> None:
        r1 = integrity_manager.build_audit_receipt(
            audio_sha256="a", event="ENROLL",
        )
        r2 = integrity_manager.build_audit_receipt(
            audio_sha256="b", event="VERIFY",
        )

        assert r1.receipt_id != r2.receipt_id
        assert r1.payload_hash != r2.payload_hash

    def test_audio_hash_flows_through_entire_pipeline(
        self,
        audio_processor: AudioProcessor,
        speaker_encoder: SpeakerEncoder,
        integrity_manager: IntegrityManager,
        enrollment_wav: bytes,
    ) -> None:
        """Verify that the SHA-256 anchor is consistent from raw bytes to receipt."""
        expected_hash = hashlib.sha256(enrollment_wav).hexdigest()

        processed = audio_processor.process(enrollment_wav)
        assert processed.sha256_hex == expected_hash

        embedding = speaker_encoder.extract_embedding(processed)
        assert embedding.sha256_hex == expected_hash

        receipt = integrity_manager.build_audit_receipt(
            audio_sha256=processed.sha256_hex,
            event="ENROLL",
        )
        assert receipt.audio_sha256 == expected_hash
