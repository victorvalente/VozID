"""Unit tests for vozid.core.biometrics — SpeakerEncoder."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from config.settings import BiometricsSettings
from vozid.common.exceptions import EmbeddingExtractionError, ScoringError
from vozid.core.biometrics import (
    Decision,
    SpeakerEncoder,
    VerificationResult,
    VoiceEmbedding,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_embedding(
    dim: int = 192,
    fill: float = 1.0,
    sha256_hex: str = "abc",
) -> VoiceEmbedding:
    """Create an L2-normalised VoiceEmbedding for testing."""
    vec = np.full(dim, fill, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return VoiceEmbedding(
        vector=vec,
        embedding_dim=dim,
        model_source="test",
        sha256_hex=sha256_hex,
    )


def _make_random_embedding(
    dim: int = 192,
    seed: int = 0,
    sha256_hex: str = "abc",
) -> VoiceEmbedding:
    """Create a random L2-normalised VoiceEmbedding."""
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return VoiceEmbedding(
        vector=vec,
        embedding_dim=dim,
        model_source="test",
        sha256_hex=sha256_hex,
    )


# ---------------------------------------------------------------------------
# VoiceEmbedding dataclass
# ---------------------------------------------------------------------------


class TestVoiceEmbedding:
    """Tests for the VoiceEmbedding container."""

    def test_to_list_returns_python_floats(self) -> None:
        vec = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        emb = VoiceEmbedding(
            vector=vec, embedding_dim=3, model_source="test", sha256_hex="abc",
        )
        result = emb.to_list()
        assert isinstance(result, list)
        assert len(result) == 3
        assert all(isinstance(v, float) for v in result)

    def test_frozen_rejects_mutation(self) -> None:
        emb = _make_embedding(dim=3)
        with pytest.raises(AttributeError):
            emb.embedding_dim = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Score normalisation
# ---------------------------------------------------------------------------


class TestScoreNormalisation:
    """Tests for the [-1, 1] → [0, 1] mapping."""

    def test_minus_one_maps_to_zero(self) -> None:
        assert SpeakerEncoder._normalise_score(-1.0) == 0.0

    def test_plus_one_maps_to_one(self) -> None:
        assert SpeakerEncoder._normalise_score(1.0) == 1.0

    def test_zero_maps_to_half(self) -> None:
        assert SpeakerEncoder._normalise_score(0.0) == 0.5

    def test_linear_midpoint(self) -> None:
        assert SpeakerEncoder._normalise_score(0.5) == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Embedding pair validation
# ---------------------------------------------------------------------------


class TestValidateEmbeddingPair:
    """Tests for pre-flight checks on embedding pairs."""

    def test_matching_dimensions_pass(self) -> None:
        a = _make_embedding(192)
        b = _make_embedding(192)
        SpeakerEncoder._validate_embedding_pair(a, b)  # Should not raise

    def test_mismatched_dimensions_raise(self) -> None:
        a = _make_embedding(192)
        b = _make_embedding(256)
        with pytest.raises(ScoringError, match="mismatch"):
            SpeakerEncoder._validate_embedding_pair(a, b)

    def test_zero_length_raises(self) -> None:
        a = VoiceEmbedding(
            vector=np.array([], dtype=np.float32),
            embedding_dim=0,
            model_source="test",
            sha256_hex="abc",
        )
        with pytest.raises(ScoringError):
            SpeakerEncoder._validate_embedding_pair(a, a)

    def test_degenerate_all_zeros_raises(self) -> None:
        a = VoiceEmbedding(
            vector=np.zeros(192, dtype=np.float32),
            embedding_dim=192,
            model_source="test",
            sha256_hex="abc",
        )
        b = _make_embedding(192)
        with pytest.raises(ScoringError, match="[Dd]egenerate"):
            SpeakerEncoder._validate_embedding_pair(a, b)


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


class TestComputeSimilarity:
    """Tests for cosine similarity computation."""

    @pytest.fixture()
    def encoder(self, biometrics_settings: BiometricsSettings) -> SpeakerEncoder:
        return SpeakerEncoder(biometrics_settings)

    def test_identical_vectors_score_one(self, encoder: SpeakerEncoder) -> None:
        a = _make_random_embedding(seed=42)
        b = _make_random_embedding(seed=42)
        score, raw = encoder.compute_similarity(a, b)
        assert score == pytest.approx(1.0, abs=0.001)
        assert raw == pytest.approx(1.0, abs=0.001)

    def test_opposite_vectors_score_zero(self, encoder: SpeakerEncoder) -> None:
        vec = np.random.default_rng(42).standard_normal(192).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        a = VoiceEmbedding(
            vector=vec, embedding_dim=192, model_source="test", sha256_hex="a",
        )
        b = VoiceEmbedding(
            vector=-vec, embedding_dim=192, model_source="test", sha256_hex="b",
        )
        score, raw = encoder.compute_similarity(a, b)
        assert score == pytest.approx(0.0, abs=0.001)
        assert raw == pytest.approx(-1.0, abs=0.001)

    def test_orthogonal_vectors_score_half(self, encoder: SpeakerEncoder) -> None:
        a_vec = np.zeros(192, dtype=np.float32)
        a_vec[0] = 1.0
        b_vec = np.zeros(192, dtype=np.float32)
        b_vec[1] = 1.0
        a = VoiceEmbedding(
            vector=a_vec, embedding_dim=192, model_source="test", sha256_hex="a",
        )
        b = VoiceEmbedding(
            vector=b_vec, embedding_dim=192, model_source="test", sha256_hex="b",
        )
        score, raw = encoder.compute_similarity(a, b)
        assert score == pytest.approx(0.5, abs=0.001)
        assert raw == pytest.approx(0.0, abs=0.001)

    def test_score_within_bounds(self, encoder: SpeakerEncoder) -> None:
        a = _make_random_embedding(seed=10)
        b = _make_random_embedding(seed=20)
        score, raw = encoder.compute_similarity(a, b)
        assert 0.0 <= score <= 1.0
        assert -1.0 <= raw <= 1.0


# ---------------------------------------------------------------------------
# Verification (ACCEPT / REJECT)
# ---------------------------------------------------------------------------


class TestVerify:
    """Tests for the 1:1 verify method."""

    @pytest.fixture()
    def encoder(self) -> SpeakerEncoder:
        return SpeakerEncoder(BiometricsSettings(similarity_threshold=0.6))

    def test_accept_when_identical(self, encoder: SpeakerEncoder) -> None:
        a = _make_random_embedding(seed=42, sha256_hex="enroll")
        b = _make_random_embedding(seed=42, sha256_hex="probe")
        result = encoder.verify(a, b)
        assert result.decision is Decision.ACCEPT
        assert result.score >= 0.6

    def test_reject_when_different(self, encoder: SpeakerEncoder) -> None:
        a = _make_random_embedding(seed=1, sha256_hex="enroll")
        b = _make_random_embedding(seed=999, sha256_hex="probe")
        result = encoder.verify(a, b)
        # Random high-dim vectors are nearly orthogonal → score ≈ 0.5
        assert result.decision is Decision.REJECT

    def test_result_metadata(self, encoder: SpeakerEncoder) -> None:
        a = _make_random_embedding(seed=42, sha256_hex="enroll_hash")
        b = _make_random_embedding(seed=42, sha256_hex="probe_hash")
        result = encoder.verify(a, b)
        assert isinstance(result, VerificationResult)
        assert result.enrollment_sha256 == "enroll_hash"
        assert result.probe_sha256 == "probe_hash"
        assert result.threshold == 0.6
        assert 0.0 <= result.score <= 1.0
        assert -1.0 <= result.raw_score <= 1.0


# ---------------------------------------------------------------------------
# Embedding extraction (mocked model)
# ---------------------------------------------------------------------------


class TestExtractEmbedding:
    """Tests for extract_embedding with a mocked ECAPA-TDNN model."""

    def _make_mock_audio(self) -> MagicMock:
        audio = MagicMock()
        audio.signal = np.random.default_rng(0).standard_normal(16_000).astype(
            np.float32,
        )
        audio.sha256_hex = "test_hash_abc"
        return audio

    def test_returns_voice_embedding(self) -> None:
        settings = BiometricsSettings(embedding_dim=192, model_source="test-model")
        encoder = SpeakerEncoder(settings)

        mock_model = MagicMock()
        mock_model.encode_batch.return_value = torch.randn(1, 1, 192)
        encoder._model = mock_model

        result = encoder.extract_embedding(self._make_mock_audio())
        assert isinstance(result, VoiceEmbedding)
        assert result.embedding_dim == 192
        assert result.model_source == "test-model"
        assert result.sha256_hex == "test_hash_abc"
        assert result.vector.shape == (192,)

    def test_embedding_is_l2_normalised(self) -> None:
        settings = BiometricsSettings(embedding_dim=192)
        encoder = SpeakerEncoder(settings)

        mock_model = MagicMock()
        mock_model.encode_batch.return_value = torch.randn(1, 1, 192)
        encoder._model = mock_model

        result = encoder.extract_embedding(self._make_mock_audio())
        assert np.linalg.norm(result.vector) == pytest.approx(1.0, abs=0.01)

    def test_wrong_embedding_dim_raises(self) -> None:
        settings = BiometricsSettings(embedding_dim=192)
        encoder = SpeakerEncoder(settings)

        mock_model = MagicMock()
        mock_model.encode_batch.return_value = torch.randn(1, 1, 256)
        encoder._model = mock_model

        with pytest.raises(EmbeddingExtractionError, match="Unexpected embedding shape"):
            encoder.extract_embedding(self._make_mock_audio())

    def test_forward_pass_failure_raises(self) -> None:
        settings = BiometricsSettings(embedding_dim=192)
        encoder = SpeakerEncoder(settings)

        mock_model = MagicMock()
        mock_model.encode_batch.side_effect = RuntimeError("GPU OOM")
        encoder._model = mock_model

        with pytest.raises(EmbeddingExtractionError, match="forward pass failed"):
            encoder.extract_embedding(self._make_mock_audio())


# ---------------------------------------------------------------------------
# Model loading state
# ---------------------------------------------------------------------------


class TestIsLoaded:
    """Tests for the is_loaded property."""

    def test_not_loaded_initially(self, biometrics_settings: BiometricsSettings) -> None:
        encoder = SpeakerEncoder(biometrics_settings)
        assert encoder.is_loaded is False

    def test_loaded_after_model_set(
        self, biometrics_settings: BiometricsSettings,
    ) -> None:
        encoder = SpeakerEncoder(biometrics_settings)
        encoder._model = MagicMock()
        assert encoder.is_loaded is True


# ---------------------------------------------------------------------------
# Decision boundary tests
# ---------------------------------------------------------------------------


class TestDecisionBoundary:
    """Verify the ACCEPT/REJECT threshold is applied correctly at boundaries."""

    def test_identical_vectors_score_is_exactly_one(self) -> None:
        """Guard: if scoring was broken, identical vectors wouldn't score 1.0."""
        encoder = SpeakerEncoder(BiometricsSettings(similarity_threshold=0.5))
        a = _make_random_embedding(seed=42, sha256_hex="a")
        b = _make_random_embedding(seed=42, sha256_hex="b")
        result = encoder.verify(a, b)
        assert result.score == pytest.approx(1.0, abs=0.001)
        assert result.decision is Decision.ACCEPT

    def test_score_at_threshold_is_accept(self) -> None:
        """Score exactly at threshold → ACCEPT (>= semantics)."""
        # Use threshold=0.5, then create orthogonal vectors → raw_score=0 → norm=0.5
        encoder = SpeakerEncoder(BiometricsSettings(similarity_threshold=0.5))
        a_vec = np.zeros(192, dtype=np.float32)
        a_vec[0] = 1.0
        b_vec = np.zeros(192, dtype=np.float32)
        b_vec[1] = 1.0
        a = VoiceEmbedding(vector=a_vec, embedding_dim=192, model_source="t", sha256_hex="a")
        b = VoiceEmbedding(vector=b_vec, embedding_dim=192, model_source="t", sha256_hex="b")
        result = encoder.verify(a, b)
        assert result.score == pytest.approx(0.5, abs=0.001)
        assert result.decision is Decision.ACCEPT

    def test_score_below_threshold_is_reject(self) -> None:
        """Score below threshold → REJECT."""
        # threshold=0.501 > orthogonal score of 0.5
        encoder = SpeakerEncoder(BiometricsSettings(similarity_threshold=0.501))
        a_vec = np.zeros(192, dtype=np.float32)
        a_vec[0] = 1.0
        b_vec = np.zeros(192, dtype=np.float32)
        b_vec[1] = 1.0
        a = VoiceEmbedding(vector=a_vec, embedding_dim=192, model_source="t", sha256_hex="a")
        b = VoiceEmbedding(vector=b_vec, embedding_dim=192, model_source="t", sha256_hex="b")
        result = encoder.verify(a, b)
        assert result.decision is Decision.REJECT

    def test_l2_normalisation_transforms_non_unit_vector(self) -> None:
        """Guard: verify L2 normalisation actually changes a non-unit vector."""
        settings = BiometricsSettings(embedding_dim=192)
        encoder = SpeakerEncoder(settings)

        mock_model = MagicMock()
        # Return a vector with norm >> 1 to verify normalisation
        raw_vec = torch.randn(1, 1, 192) * 10.0  # large norm
        mock_model.encode_batch.return_value = raw_vec
        encoder._model = mock_model

        audio = MagicMock()
        audio.signal = np.random.default_rng(0).standard_normal(16_000).astype(np.float32)
        audio.sha256_hex = "test"

        result = encoder.extract_embedding(audio)
        # After L2 normalisation, norm must be 1.0
        assert np.linalg.norm(result.vector) == pytest.approx(1.0, abs=0.01)
        # The original vector had norm >> 1, so values should be scaled down
        assert np.max(np.abs(result.vector)) < 1.0
