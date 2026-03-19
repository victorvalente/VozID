"""FastAPI dependency-injection wiring for VozID core services.

All heavy objects (ML models, crypto managers) are created **once** at
application start-up and reused across requests via FastAPI's ``Depends``
mechanism.

Usage in route functions::

    @router.post("/enroll")
    async def enroll(
        services: ServiceContainer = Depends(get_services),
    ) -> ...:
        audio = services.dsp.process(raw_bytes)
"""

from __future__ import annotations

from functools import lru_cache

from config.settings import AppSettings, get_settings
from vozid.core.biometrics import SpeakerEncoder
from vozid.core.dsp import AudioProcessor
from vozid.core.liveness import LivenessVerifier
from vozid.core.security import IntegrityManager


class ServiceContainer:
    """Singleton-ish bag of initialised core services.

    Constructed once during app start-up, then injected into every request
    handler.  All heavy resources are created eagerly so that configuration
    errors surface at boot rather than on the first request.
    """

    __slots__ = (
        "settings",
        "dsp",
        "encoder",
        "liveness",
        "security",
        "policy",
        "antispoof_pipeline",
        "template_protector",
        "capture_security",
        "orchestrator",
    )

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.dsp = AudioProcessor(settings.audio)
        self.encoder = SpeakerEncoder(settings.biometrics)
        self.liveness = LivenessVerifier(settings.liveness)
        self.security = IntegrityManager(settings.security)

        # -- New subsystems (None when disabled) --
        from vozid.core.policy import ProfilePolicy

        self.policy = ProfilePolicy.from_settings(settings)

        # Anti-spoofing pipeline
        self.antispoof_pipeline = self._build_antispoof(settings)

        # Template protection
        if settings.template_protection.enabled:
            from vozid.core.template_protection import TemplateProtector
            self.template_protector = TemplateProtector(settings.template_protection)
        else:
            self.template_protector = None

        # Capture security
        if settings.capture_security.enabled:
            from vozid.core.capture_security import CaptureSecurityManager
            self.capture_security = CaptureSecurityManager(settings.capture_security)
        else:
            self.capture_security = None

        # Orchestrator
        from vozid.core.orchestrator import VerificationOrchestrator

        self.orchestrator = VerificationOrchestrator(
            dsp=self.dsp,
            encoder=self.encoder,
            liveness=self.liveness,
            security=self.security,
            policy=self.policy,
            antispoof_pipeline=self.antispoof_pipeline,
            template_protector=self.template_protector,
            capture_security=self.capture_security,
        )

    @staticmethod
    def _build_antispoof(settings: AppSettings) -> object | None:
        """Build the anti-spoofing pipeline if any tier is enabled."""
        as_cfg = settings.anti_spoofing
        any_enabled = (
            as_cfg.tier1_enabled
            or as_cfg.tier2_neural_enabled
            or as_cfg.tier2_challenge_enabled
            or as_cfg.tier3_enabled
        )
        if not any_enabled:
            return None

        from vozid.core.antispoof.pipeline import AntiSpoofPipeline

        tier1_checks = ()
        tier2_checks = ()
        tier3_checks = ()

        if as_cfg.tier1_enabled:
            from vozid.core.antispoof.tier1_spectral import SpectralAntiSpoofCheck
            tier1_checks = (SpectralAntiSpoofCheck(as_cfg),)

        if as_cfg.tier2_neural_enabled:
            from vozid.core.antispoof.tier2_neural import DeepAntiSpoofCheck
            tier2_checks = tier2_checks + (DeepAntiSpoofCheck(as_cfg),)

        if as_cfg.tier2_challenge_enabled:
            # The challenge check is created later using the liveness verifier
            # For now we'll skip it in the pipeline build
            pass

        if as_cfg.tier3_enabled:
            from vozid.core.antispoof.tier3_forensic import ForensicScanner
            tier3_checks = (ForensicScanner(),)

        return AntiSpoofPipeline(
            settings=as_cfg,
            tier1_checks=tier1_checks,
            tier2_checks=tier2_checks,
            tier3_checks=tier3_checks,
        )


@lru_cache(maxsize=1)
def _build_container() -> ServiceContainer:
    """Build the container exactly once (cached)."""
    return ServiceContainer(get_settings())


def get_services() -> ServiceContainer:
    """FastAPI dependency that provides the shared ``ServiceContainer``."""
    return _build_container()
