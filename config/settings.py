"""Application-wide configuration via Pydantic Settings.

All values can be overridden through environment variables prefixed with
``VOZID_`` (e.g. ``VOZID_TARGET_SAMPLE_RATE=8000``).
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class AudioSettings(BaseSettings):
    """DSP pipeline tunables."""

    model_config = {"env_prefix": "VOZID_"}

    target_sample_rate: int = Field(
        default=16_000,
        description="Canonical sample rate in Hz. All audio is resampled to this.",
    )
    min_speech_duration_sec: float = Field(
        default=0.5,
        description="Minimum seconds of detected speech required after VAD.",
    )
    max_audio_duration_sec: float = Field(
        default=30.0,
        description="Hard ceiling on input duration to bound memory usage.",
    )
    max_audio_bytes: int = Field(
        default=10 * 1024 * 1024,
        description="Maximum raw upload size in bytes (10 MiB default).",
    )
    pre_emphasis_coeff: float = Field(
        default=0.97,
        description="Pre-emphasis filter coefficient (0 disables).",
    )
    vad_aggressiveness: int = Field(
        default=3,
        ge=0,
        le=3,
        description="WebRTC VAD aggressiveness (0=least, 3=most aggressive).",
    )
    vad_frame_duration_ms: int = Field(
        default=30,
        description="VAD frame size in milliseconds. Must be 10, 20, or 30.",
    )
    n_mels: int = Field(
        default=80,
        description="Number of Mel filter banks for spectrogram extraction.",
    )
    n_fft: int = Field(
        default=512,
        description="FFT window size.",
    )
    hop_length: int = Field(
        default=160,
        description="Hop length in samples (10 ms at 16 kHz).",
    )
    win_length: int = Field(
        default=400,
        description="Window length in samples (25 ms at 16 kHz).",
    )


class BiometricsSettings(BaseSettings):
    """Speaker-encoder and scoring tunables."""

    model_config = {"env_prefix": "VOZID_BIO_"}

    model_source: str = Field(
        default="speechbrain/spkrec-ecapa-voxceleb",
        description=(
            "HuggingFace Hub ID or local path to the pre-trained ECAPA-TDNN model. "
            "SpeechBrain will download and cache the model on first use."
        ),
    )
    model_cache_dir: str = Field(
        default="pretrained_models/spkrec-ecapa-voxceleb",
        description="Local directory where the downloaded model weights are cached.",
    )
    embedding_dim: int = Field(
        default=192,
        description="Expected dimensionality of the x-vector embeddings.",
    )
    similarity_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description=(
            "Cosine-similarity decision threshold on the normalised [0, 1] scale. "
            "Scores >= threshold → ACCEPT. Tune to balance FAR/FRR."
        ),
    )
    score_precision: int = Field(
        default=6,
        description="Decimal places to retain in the similarity score (avoids float noise).",
    )
    run_device: str = Field(
        default="cpu",
        description="Torch device for inference ('cpu', 'cuda', 'mps').",
    )


class LivenessSettings(BaseSettings):
    """Anti-spoofing challenge-response tunables."""

    model_config = {"env_prefix": "VOZID_LIVE_"}

    whisper_model_size: str = Field(
        default="base",
        description=(
            "Whisper model variant: 'tiny', 'base', 'small', 'medium', 'large'. "
            "Larger models are more accurate but slower and need more VRAM."
        ),
    )
    whisper_device: str = Field(
        default="cpu",
        description="Torch device for Whisper inference ('cpu', 'cuda', 'mps').",
    )
    whisper_language: str | None = Field(
        default=None,
        description=(
            "ISO-639-1 language code to force (e.g. 'pt', 'en'). "
            "None = auto-detect."
        ),
    )
    whisper_fp16: bool = Field(
        default=False,
        description="Use FP16 for Whisper inference. Set True on CUDA for speed.",
    )
    challenge_type: str = Field(
        default="DIGIT_SEQUENCE",
        description="Challenge mode: 'DIGIT_SEQUENCE' or 'WORD_SEQUENCE'.",
    )
    digit_count: int = Field(
        default=5,
        ge=3,
        le=10,
        description="Number of random digits in a DIGIT_SEQUENCE challenge.",
    )
    word_count: int = Field(
        default=4,
        ge=2,
        le=8,
        description="Number of random words in a WORD_SEQUENCE challenge.",
    )
    challenge_ttl_sec: int = Field(
        default=60,
        ge=10,
        le=300,
        description="Time-to-live for a challenge token in seconds.",
    )
    min_match_ratio: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum SequenceMatcher ratio between transcription and expected "
            "text. Below this the liveness check fails."
        ),
    )
    hmac_secret: str = Field(
        default="CHANGE-ME-IN-PRODUCTION",
        description=(
            "HMAC-SHA256 secret for signing challenge tokens. "
            "MUST be overridden via VOZID_LIVE_HMAC_SECRET in production."
        ),
    )


class SecuritySettings(BaseSettings):
    """Cryptographic and chain-of-custody tunables."""

    model_config = {"env_prefix": "VOZID_SEC_"}

    hash_algorithm: str = Field(
        default="sha256",
        description="Hash algorithm for audio integrity fingerprints.",
    )
    signing_algorithm: str = Field(
        default="ECDSA_P256",
        description=(
            "Digital-signature algorithm: 'ECDSA_P256' (recommended) or "
            "'RSA_PSS_2048'. ECDSA is faster and produces smaller signatures."
        ),
    )
    private_key_pem: str | None = Field(
        default=None,
        description=(
            "PEM-encoded private key as a string (e.g. loaded from a vault). "
            "Takes precedence over private_key_path."
        ),
    )
    private_key_path: str | None = Field(
        default=None,
        description="File-system path to a PEM-encoded private key.",
    )
    public_key_pem: str | None = Field(
        default=None,
        description=(
            "PEM-encoded public key as a string. "
            "Takes precedence over public_key_path."
        ),
    )
    public_key_path: str | None = Field(
        default=None,
        description="File-system path to a PEM-encoded public key.",
    )
    receipt_issuer: str = Field(
        default="VozID",
        description="Issuer name embedded in audit receipts.",
    )
    receipt_version: str = Field(
        default="1.0",
        description="Schema version for audit receipts.",
    )


# ---------------------------------------------------------------------------
# New subsystem settings
# ---------------------------------------------------------------------------


class AntiSpoofSettings(BaseSettings):
    """Multi-tiered anti-spoofing pipeline tunables."""

    model_config = {"env_prefix": "VOZID_AS_"}

    tier1_enabled: bool = Field(
        default=False,
        description="Enable Tier 1 spectral anti-spoofing checks.",
    )
    tier2_neural_enabled: bool = Field(
        default=False,
        description="Enable Tier 2 neural (Wav2Vec2/HuBERT) anti-spoofing.",
    )
    tier2_challenge_enabled: bool = Field(
        default=False,
        description="Enable Tier 2 challenge-response (wraps liveness verifier).",
    )
    tier3_enabled: bool = Field(
        default=False,
        description="Enable Tier 3 async forensic scanning.",
    )
    tier1_model_path: str | None = Field(
        default=None,
        description="Path to the joblib-serialised Tier 1 classifier (GMM/SVM).",
    )
    tier1_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for Tier 1 spoof detection.",
    )
    tier2_model_source: str = Field(
        default="facebook/wav2vec2-base",
        description="HuggingFace model ID for Tier 2 neural anti-spoofing.",
    )
    tier2_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for Tier 2 neural spoof detection.",
    )
    tier2_device: str = Field(
        default="cpu",
        description="Torch device for Tier 2 model inference.",
    )


class TemplateProtectionSettings(BaseSettings):
    """BioHash template protection tunables."""

    model_config = {"env_prefix": "VOZID_TPL_"}

    enabled: bool = Field(
        default=False,
        description="Enable cancelable biometric template protection.",
    )
    projection_dim: int = Field(
        default=512,
        description="Dimensionality of the random projection space.",
    )
    similarity_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Hamming similarity threshold for protected template verification.",
    )
    salt_length: int = Field(
        default=32,
        description="Length of the random salt in bytes.",
    )


class CaptureSecuritySettings(BaseSettings):
    """Point-of-capture security tunables."""

    model_config = {"env_prefix": "VOZID_CAP_"}

    enabled: bool = Field(
        default=False,
        description="Enable capture security analysis.",
    )
    require_attestation: bool = Field(
        default=False,
        description="Require cryptographic device attestation for verification.",
    )
    environment_analysis_enabled: bool = Field(
        default=True,
        description="Enable non-cryptographic environment analysis.",
    )
    snr_suspicious_threshold_db: float = Field(
        default=5.0,
        description="SNR below this is flagged as an anomaly.",
    )
    max_anomaly_flags_plausible: int = Field(
        default=2,
        description="Max anomaly flags before verdict is REJECTED (without attestation).",
    )


class DatasetSettings(BaseSettings):
    """External dataset paths for training and evaluation."""

    model_config = {"env_prefix": "VOZID_DATASET_"}

    root_dir: str | None = Field(
        default=None,
        description=(
            "Root directory of the Voice_DataBases folder. When set, category "
            "directories are resolved relative to this path unless overridden."
        ),
    )
    speaker_verification_dir: str | None = Field(
        default=None,
        description="Path to speaker verification datasets (overrides root_dir/speaker_verification).",
    )
    anti_spoofing_dir: str | None = Field(
        default=None,
        description="Path to anti-spoofing datasets (overrides root_dir/anti_spoofing).",
    )
    speech_recognition_dir: str | None = Field(
        default=None,
        description="Path to speech recognition datasets (overrides root_dir/speech_recognition).",
    )

    def resolve_speaker_verification(self) -> "Path | None":
        """Resolve the speaker verification dataset directory."""
        from pathlib import Path

        if self.speaker_verification_dir:
            return Path(self.speaker_verification_dir)
        if self.root_dir:
            return Path(self.root_dir) / "speaker_verification"
        return None

    def resolve_anti_spoofing(self) -> "Path | None":
        """Resolve the anti-spoofing dataset directory."""
        from pathlib import Path

        if self.anti_spoofing_dir:
            return Path(self.anti_spoofing_dir)
        if self.root_dir:
            return Path(self.root_dir) / "anti_spoofing"
        return None

    def resolve_speech_recognition(self) -> "Path | None":
        """Resolve the speech recognition dataset directory."""
        from pathlib import Path

        if self.speech_recognition_dir:
            return Path(self.speech_recognition_dir)
        if self.root_dir:
            return Path(self.root_dir) / "speech_recognition"
        return None


class AppSettings(BaseSettings):
    """Top-level settings aggregating all sub-configs."""

    model_config = {"env_prefix": "VOZID_"}

    debug: bool = False
    log_json: bool = True
    log_level: str = "INFO"
    profile: str | None = Field(
        default=None,
        description=(
            "Named configuration profile: 'A' (Low Friction), 'B' (Standard "
            "Enterprise), 'C' (Forensic Zero-Trust). When set, profile presets "
            "are applied first, then env vars override on top."
        ),
    )

    audio: AudioSettings = Field(default_factory=AudioSettings)
    biometrics: BiometricsSettings = Field(default_factory=BiometricsSettings)
    liveness: LivenessSettings = Field(default_factory=LivenessSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    anti_spoofing: AntiSpoofSettings = Field(default_factory=AntiSpoofSettings)
    template_protection: TemplateProtectionSettings = Field(
        default_factory=TemplateProtectionSettings,
    )
    capture_security: CaptureSecuritySettings = Field(
        default_factory=CaptureSecuritySettings,
    )
    datasets: DatasetSettings = Field(default_factory=DatasetSettings)


def get_settings() -> AppSettings:
    """Factory that builds settings from environment / defaults.

    If ``VOZID_PROFILE`` is set, the corresponding profile preset is
    loaded first and then environment variables override on top.

    The layering order is: code defaults < profile preset < env vars.
    Profile presets are injected as temporary env vars so that real
    env vars always win (pydantic-settings' natural precedence).
    """
    import os

    profile_name = os.environ.get("VOZID_PROFILE")
    if profile_name is None:
        return AppSettings()

    from config.profiles import PROFILE_PRESETS, ProfileName

    try:
        profile = ProfileName(profile_name)
    except ValueError:
        from vozid.common.exceptions import ProfileError

        raise ProfileError(
            f"Unknown profile '{profile_name}'. "
            f"Valid profiles: {', '.join(p.value for p in ProfileName)}",
        )

    preset = PROFILE_PRESETS[profile]

    # Map subsystem → (env_prefix, overrides dict)
    _SUBSYSTEM_PREFIX: dict[str, str] = {
        "anti_spoofing": "VOZID_AS_",
        "template_protection": "VOZID_TPL_",
        "capture_security": "VOZID_CAP_",
        "liveness": "VOZID_LIVE_",
    }

    injected_keys: list[str] = []
    for subsystem, overrides in [
        ("anti_spoofing", preset.anti_spoofing),
        ("template_protection", preset.template_protection),
        ("capture_security", preset.capture_security),
        ("liveness", preset.liveness),
    ]:
        prefix = _SUBSYSTEM_PREFIX[subsystem]
        for key, value in overrides.items():
            env_key = f"{prefix}{key.upper()}"
            if env_key not in os.environ:
                os.environ[env_key] = str(value).lower() if isinstance(value, bool) else str(value)
                injected_keys.append(env_key)

    try:
        settings = AppSettings(profile=profile_name)
    finally:
        # Clean up injected env vars so they don't leak
        for key in injected_keys:
            os.environ.pop(key, None)

    return settings
