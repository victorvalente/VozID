"""Tests for template protection (BioHash)."""

from __future__ import annotations

import numpy as np
import pytest

from config.settings import TemplateProtectionSettings
from vozid.core.biometrics import Decision, VoiceEmbedding
from vozid.core.template_protection import (
    ProtectedTemplate,
    ProtectedVerificationResult,
    TemplateProtector,
    TemplateVersion,
)


@pytest.fixture()
def settings() -> TemplateProtectionSettings:
    return TemplateProtectionSettings(
        enabled=True,
        projection_dim=512,
        similarity_threshold=0.65,
        salt_length=32,
    )


@pytest.fixture()
def protector(settings: TemplateProtectionSettings) -> TemplateProtector:
    return TemplateProtector(settings)


def _make_embedding(seed: int = 42, dim: int = 192) -> VoiceEmbedding:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    vec = vec / np.linalg.norm(vec)  # L2 normalise
    return VoiceEmbedding(
        vector=vec,
        embedding_dim=dim,
        model_source="test-model",
        sha256_hex=f"hash-{seed}",
    )


class TestHKDFDerivation:
    def test_deterministic(self) -> None:
        seed1 = TemplateProtector._derive_seed(b"secret", b"salt")
        seed2 = TemplateProtector._derive_seed(b"secret", b"salt")
        assert seed1 == seed2

    def test_different_secret_different_seed(self) -> None:
        s1 = TemplateProtector._derive_seed(b"secret-a", b"salt")
        s2 = TemplateProtector._derive_seed(b"secret-b", b"salt")
        assert s1 != s2

    def test_different_salt_different_seed(self) -> None:
        s1 = TemplateProtector._derive_seed(b"secret", b"salt-a")
        s2 = TemplateProtector._derive_seed(b"secret", b"salt-b")
        assert s1 != s2

    def test_seed_length(self) -> None:
        seed = TemplateProtector._derive_seed(b"secret", b"salt")
        assert len(seed) == 64


class TestProjectionMatrix:
    def test_shape(self) -> None:
        seed = TemplateProtector._derive_seed(b"secret", b"salt")
        matrix = TemplateProtector._generate_projection_matrix(seed, 512, 192)
        assert matrix.shape == (512, 192)

    def test_deterministic(self) -> None:
        seed = TemplateProtector._derive_seed(b"secret", b"salt")
        m1 = TemplateProtector._generate_projection_matrix(seed, 512, 192)
        m2 = TemplateProtector._generate_projection_matrix(seed, 512, 192)
        np.testing.assert_array_equal(m1, m2)


class TestProtect:
    def test_returns_protected_template(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        template = protector.protect(embedding, b"user-secret")

        assert isinstance(template, ProtectedTemplate)
        assert template.version is TemplateVersion.V1
        assert template.projection_dim == 512
        assert len(template.salt) == 32
        assert len(template.template_hash) == 64  # SHA-256 hex
        assert template.audio_sha256 == embedding.sha256_hex
        assert template.model_source == embedding.model_source

    def test_same_input_same_salt_same_template(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        salt = b"fixed-salt-for-test-32-bytes!!!!!"
        t1 = protector.protect(embedding, b"secret", salt=salt)
        t2 = protector.protect(embedding, b"secret", salt=salt)

        assert t1.template_hash == t2.template_hash
        assert t1.binary_template == t2.binary_template

    def test_different_secret_different_template(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        salt = b"fixed-salt-for-test-32-bytes!!!!!"
        t1 = protector.protect(embedding, b"secret-1", salt=salt)
        t2 = protector.protect(embedding, b"secret-2", salt=salt)

        assert t1.template_hash != t2.template_hash

    def test_random_salt_generation(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        t1 = protector.protect(embedding, b"secret")
        t2 = protector.protect(embedding, b"secret")
        # Random salts → different templates
        assert t1.salt != t2.salt


class TestBinarisation:
    def test_binary_template_is_bytes(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        template = protector.protect(embedding, b"secret")
        assert isinstance(template.binary_template, bytes)
        assert len(template.binary_template) > 0


class TestVerifyProtected:
    def test_same_embedding_same_secret_passes(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        salt = b"fixed-salt-for-test-32-bytes!!!!!"

        enrollment = protector.protect(embedding, b"secret", salt=salt)
        probe = protector.protect(embedding, b"secret", salt=salt)

        result = protector.verify_protected(enrollment, probe)
        assert result.decision is Decision.ACCEPT
        assert result.score == 1.0
        assert result.hamming_distance == 0

    def test_different_embeddings_low_score(self, protector: TemplateProtector) -> None:
        emb1 = _make_embedding(seed=1)
        emb2 = _make_embedding(seed=2)
        salt = b"fixed-salt-for-test-32-bytes!!!!!"

        enrollment = protector.protect(emb1, b"secret", salt=salt)
        probe = protector.protect(emb2, b"secret", salt=salt)

        result = protector.verify_protected(enrollment, probe)
        # Different embeddings should have lower (but not necessarily zero) score
        assert result.score < 1.0

    def test_dimension_mismatch_raises(self) -> None:
        from vozid.common.exceptions import TemplateVerificationError

        settings256 = TemplateProtectionSettings(projection_dim=256)
        settings512 = TemplateProtectionSettings(projection_dim=512)

        p256 = TemplateProtector(settings256)
        p512 = TemplateProtector(settings512)

        emb = _make_embedding()
        salt = b"fixed-salt-for-test-32-bytes!!!!!"

        t256 = p256.protect(emb, b"secret", salt=salt)
        t512 = p512.protect(emb, b"secret", salt=salt)

        with pytest.raises(TemplateVerificationError, match="dimension mismatch"):
            p512.verify_protected(t256, t512)


class TestCancelability:
    """Cancelability: new secret → completely different template → old one useless."""

    def test_new_secret_invalidates_old_template(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        salt = b"fixed-salt-for-test-32-bytes!!!!!"

        # Enroll with secret A
        enrollment = protector.protect(embedding, b"secret-A", salt=salt)
        # Verify with secret B → should fail
        probe = protector.protect(embedding, b"secret-B", salt=salt)

        result = protector.verify_protected(enrollment, probe)
        # Different projection → approximately random → score around 0.5
        # With high threshold (0.65), should REJECT
        assert result.decision is Decision.REJECT

    def test_reissue_with_same_secret_works(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        salt = b"fixed-salt-for-test-32-bytes!!!!!"

        enrollment = protector.protect(embedding, b"secret-A", salt=salt)
        probe = protector.protect(embedding, b"secret-A", salt=salt)

        result = protector.verify_protected(enrollment, probe)
        assert result.decision is Decision.ACCEPT


class TestSerialization:
    def test_to_dict_from_dict_roundtrip(self, protector: TemplateProtector) -> None:
        embedding = _make_embedding()
        template = protector.protect(embedding, b"secret")

        d = template.to_dict()
        restored = ProtectedTemplate.from_dict(d)

        assert restored.template_hash == template.template_hash
        assert restored.binary_template == template.binary_template
        assert restored.projection_dim == template.projection_dim
        assert restored.salt == template.salt
        assert restored.version == template.version
        assert restored.audio_sha256 == template.audio_sha256

    def test_from_dict_invalid_raises(self) -> None:
        from vozid.common.exceptions import TemplateProtectionError

        with pytest.raises(TemplateProtectionError):
            ProtectedTemplate.from_dict({"bad": "data"})


class TestQROrthogonalisation:
    def test_rows_orthonormal_when_proj_le_emb(self) -> None:
        """When projection_dim <= embedding_dim, rows should be orthonormal."""
        seed = TemplateProtector._derive_seed(b"secret", b"salt")
        matrix = TemplateProtector._generate_projection_matrix(seed, 64, 192)

        assert matrix.shape == (64, 192)
        gram = matrix @ matrix.T
        identity = np.eye(64, dtype=np.float32)
        np.testing.assert_allclose(gram, identity, atol=1e-5)

    def test_rows_unit_norm_when_proj_gt_emb(self) -> None:
        """When projection_dim > embedding_dim, rows should be unit-normalised."""
        seed = TemplateProtector._derive_seed(b"secret", b"salt")
        matrix = TemplateProtector._generate_projection_matrix(seed, 512, 192)

        assert matrix.shape == (512, 192)
        norms = np.linalg.norm(matrix, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
