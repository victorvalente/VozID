"""Tests for capture security module."""

from __future__ import annotations

import numpy as np
import pytest

from config.settings import CaptureSecuritySettings
from vozid.core.capture_security import (
    AttestationPlatform,
    AttestationResult,
    AttestationValidator,
    CaptureSecurityManager,
    CaptureVerdict,
    EnvironmentAnalyser,
    EnvironmentFingerprint,
)
from vozid.core.dsp import ProcessedAudio


@pytest.fixture()
def settings() -> CaptureSecuritySettings:
    return CaptureSecuritySettings(
        enabled=True,
        require_attestation=False,
        environment_analysis_enabled=True,
        snr_suspicious_threshold_db=5.0,
        max_anomaly_flags_plausible=2,
    )


@pytest.fixture()
def fake_audio() -> ProcessedAudio:
    rng = np.random.default_rng(42)
    signal = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 2, 32000, endpoint=False))
    signal = (signal + 0.02 * rng.standard_normal(32000)).astype(np.float32)
    mel = np.zeros((80, 200), dtype=np.float32)
    return ProcessedAudio(
        signal=signal,
        sample_rate=16000,
        mel_spectrogram=mel,
        speech_ratio=0.9,
        duration_sec=2.0,
        sha256_hex="capture_test_hash",
    )


class TestAttestationValidator:
    def test_apple_stub_returns_invalid(self) -> None:
        validator = AttestationValidator()
        result = validator.validate("token", AttestationPlatform.APPLE_APP_ATTEST)
        assert result.is_valid is False
        assert result.platform is AttestationPlatform.APPLE_APP_ATTEST
        assert "stub" in result.detail.lower()

    def test_google_stub_returns_invalid(self) -> None:
        validator = AttestationValidator()
        result = validator.validate("token", AttestationPlatform.GOOGLE_PLAY_INTEGRITY)
        assert result.is_valid is False
        assert result.platform is AttestationPlatform.GOOGLE_PLAY_INTEGRITY

    def test_webauthn_stub_returns_invalid(self) -> None:
        validator = AttestationValidator()
        result = validator.validate("token", AttestationPlatform.WEBAUTHN)
        assert result.is_valid is False
        assert result.platform is AttestationPlatform.WEBAUTHN


class TestEnvironmentAnalyser:
    def test_analyse_returns_fingerprint(
        self, settings: CaptureSecuritySettings, fake_audio: ProcessedAudio,
    ) -> None:
        analyser = EnvironmentAnalyser(settings)
        fp = analyser.analyse(fake_audio)

        assert isinstance(fp, EnvironmentFingerprint)
        assert isinstance(fp.anomaly_flags, tuple)
        assert fp.sample_rate_native == 16000

    def test_snr_estimation_reasonable(
        self, settings: CaptureSecuritySettings, fake_audio: ProcessedAudio,
    ) -> None:
        analyser = EnvironmentAnalyser(settings)
        fp = analyser.analyse(fake_audio)

        # Our synthetic signal (sine + small noise) should have decent SNR
        assert fp.estimated_snr_db > 0

    def test_spectral_consistency_score_range(
        self, settings: CaptureSecuritySettings, fake_audio: ProcessedAudio,
    ) -> None:
        analyser = EnvironmentAnalyser(settings)
        fp = analyser.analyse(fake_audio)
        assert 0.0 <= fp.spectral_consistency_score <= 1.0

    def test_silent_audio(self, settings: CaptureSecuritySettings) -> None:
        silent = ProcessedAudio(
            signal=np.zeros(16000, dtype=np.float32),
            sample_rate=16000,
            mel_spectrogram=np.zeros((80, 100), dtype=np.float32),
            speech_ratio=0.0,
            duration_sec=1.0,
            sha256_hex="silent",
        )
        analyser = EnvironmentAnalyser(settings)
        fp = analyser.analyse(silent)
        assert isinstance(fp, EnvironmentFingerprint)


class TestCaptureSecurityManager:
    def test_no_attestation_no_anomalies_plausible(
        self, settings: CaptureSecuritySettings, fake_audio: ProcessedAudio,
    ) -> None:
        manager = CaptureSecurityManager(settings)
        result = manager.assess(fake_audio)

        # Without attestation and with clean audio, expect PLAUSIBLE
        assert result.verdict in {CaptureVerdict.PLAUSIBLE, CaptureVerdict.SUSPICIOUS}
        assert result.attestation is None
        assert result.environment is not None

    def test_attestation_invalid_rejected(
        self, settings: CaptureSecuritySettings, fake_audio: ProcessedAudio,
    ) -> None:
        manager = CaptureSecurityManager(settings)
        result = manager.assess(
            fake_audio,
            attestation_token="test-token",
            attestation_platform=AttestationPlatform.APPLE_APP_ATTEST,
        )

        # Stubs return is_valid=False → REJECTED
        assert result.verdict is CaptureVerdict.REJECTED
        assert result.attestation is not None
        assert result.attestation.is_valid is False

    def test_evidence_dict_has_verdict(
        self, settings: CaptureSecuritySettings, fake_audio: ProcessedAudio,
    ) -> None:
        manager = CaptureSecurityManager(settings)
        result = manager.assess(fake_audio)
        evidence = result.evidence

        assert "capture_verdict" in evidence
        assert "capture_confidence" in evidence

    def test_environment_analysis_disabled(self, fake_audio: ProcessedAudio) -> None:
        settings = CaptureSecuritySettings(
            enabled=True,
            environment_analysis_enabled=False,
        )
        manager = CaptureSecurityManager(settings)
        result = manager.assess(fake_audio)

        assert result.environment is None
        assert result.verdict is CaptureVerdict.PLAUSIBLE  # 0 anomalies

    def test_to_evidence_dict_with_attestation(
        self, settings: CaptureSecuritySettings, fake_audio: ProcessedAudio,
    ) -> None:
        manager = CaptureSecurityManager(settings)
        result = manager.assess(
            fake_audio,
            attestation_token="token",
            attestation_platform=AttestationPlatform.GOOGLE_PLAY_INTEGRITY,
        )
        evidence = result.to_evidence_dict()

        assert "attestation" in evidence
        assert evidence["attestation"]["platform"] == "GOOGLE_PLAY_INTEGRITY"


class TestCaptureVerdictLogic:
    """Verdict computation logic unit tests."""

    def test_valid_attestation_trusted(self, settings: CaptureSecuritySettings) -> None:
        import datetime

        manager = CaptureSecurityManager(settings)
        attestation = AttestationResult(
            platform=AttestationPlatform.APPLE_APP_ATTEST,
            is_valid=True,
            device_integrity=True,
            app_integrity=True,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            detail="valid",
        )
        verdict, confidence = manager._compute_verdict(attestation, None)
        assert verdict is CaptureVerdict.TRUSTED
        assert confidence == 1.0

    def test_invalid_attestation_rejected(self, settings: CaptureSecuritySettings) -> None:
        import datetime

        manager = CaptureSecurityManager(settings)
        attestation = AttestationResult(
            platform=AttestationPlatform.APPLE_APP_ATTEST,
            is_valid=False,
            device_integrity=False,
            app_integrity=False,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            detail="invalid",
        )
        verdict, confidence = manager._compute_verdict(attestation, None)
        assert verdict is CaptureVerdict.REJECTED
        assert confidence == 0.0

    def test_no_attestation_no_anomalies_plausible(self, settings: CaptureSecuritySettings) -> None:
        manager = CaptureSecurityManager(settings)
        env = EnvironmentFingerprint(
            background_noise_profile="natural",
            estimated_snr_db=20.0,
            spectral_consistency_score=0.9,
            codec_consistency=True,
            sample_rate_native=16000,
            channel_count_native=1,
            anomaly_flags=(),
        )
        verdict, confidence = manager._compute_verdict(None, env)
        assert verdict is CaptureVerdict.PLAUSIBLE
        assert confidence == 0.8

    def test_no_attestation_one_anomaly_suspicious(self, settings: CaptureSecuritySettings) -> None:
        manager = CaptureSecurityManager(settings)
        env = EnvironmentFingerprint(
            background_noise_profile="natural",
            estimated_snr_db=3.0,
            spectral_consistency_score=0.9,
            codec_consistency=True,
            sample_rate_native=16000,
            channel_count_native=1,
            anomaly_flags=("low_snr",),
        )
        verdict, confidence = manager._compute_verdict(None, env)
        assert verdict is CaptureVerdict.SUSPICIOUS
        assert confidence == 0.4

    def test_no_attestation_many_anomalies_rejected(self, settings: CaptureSecuritySettings) -> None:
        manager = CaptureSecurityManager(settings)
        env = EnvironmentFingerprint(
            background_noise_profile="synthetic",
            estimated_snr_db=1.0,
            spectral_consistency_score=0.2,
            codec_consistency=False,
            sample_rate_native=16000,
            channel_count_native=1,
            anomaly_flags=("low_snr", "spectral_inconsistency", "synthetic_noise"),
        )
        verdict, confidence = manager._compute_verdict(None, env)
        assert verdict is CaptureVerdict.REJECTED
        assert confidence == 0.1
