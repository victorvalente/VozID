"""Tier 2: Deep neural anti-spoofing via Wav2Vec2/HuBERT.

Uses a HuggingFace audio classification model for binary
genuine/spoof classification.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vozid.common.exceptions import AntiSpoofError
from vozid.common.logging import get_logger
from vozid.core.antispoof._protocols import AntiSpoofCheck
from vozid.core.antispoof._types import CheckResult, SpoofVerdict, TierName

if TYPE_CHECKING:
    from config.settings import AntiSpoofSettings
    from vozid.core.dsp import ProcessedAudio

logger = get_logger(__name__)


class DeepAntiSpoofCheck(AntiSpoofCheck):
    """Tier 2 neural anti-spoofing via a HuggingFace classifier.

    Lazy-loads a ``transformers`` audio classification pipeline and
    classifies the waveform as genuine or spoof.
    """

    def __init__(self, settings: AntiSpoofSettings) -> None:
        self._cfg = settings
        self._model: Any | None = None
        self._processor: Any | None = None
        self._lock = threading.Lock()

    @property
    def check_name(self) -> str:
        return "deep_neural_classifier"

    @property
    def tier(self) -> TierName:
        return TierName.TIER2_NEURAL

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self) -> None:
        self._ensure_model()

    def run(self, audio: ProcessedAudio) -> CheckResult:
        """Classify the audio as genuine or spoof using the neural model."""
        start = time.perf_counter()

        try:
            model, processor = self._ensure_model()

            # Prepare input
            inputs = processor(
                audio.signal,
                sampling_rate=audio.sample_rate,
                return_tensors="pt",
                padding=True,
            )

            device = self._cfg.tier2_device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)

            # Assume label 0 = genuine, label 1 = spoof
            genuine_prob = float(probs[0][0].item())
            confidence = genuine_prob

            if confidence >= self._cfg.tier2_threshold:
                verdict = SpoofVerdict.GENUINE
            else:
                verdict = SpoofVerdict.SPOOF

        except AntiSpoofError:
            raise
        except Exception as exc:
            logger.warning("antispoof.tier2_neural.error", error=str(exc))
            return CheckResult(
                check_name=self.check_name,
                tier=self.tier,
                verdict=SpoofVerdict.ERROR,
                confidence=0.0,
                latency_ms=(time.perf_counter() - start) * 1000,
                details={"error": str(exc)},
            )

        latency_ms = (time.perf_counter() - start) * 1000
        return CheckResult(
            check_name=self.check_name,
            tier=self.tier,
            verdict=verdict,
            confidence=confidence,
            latency_ms=latency_ms,
        )

    def _ensure_model(self) -> tuple[Any, Any]:
        if self._model is not None:
            return self._model, self._processor

        with self._lock:
            if self._model is not None:
                return self._model, self._processor

            logger.info(
                "antispoof.tier2_neural.model.loading",
                source=self._cfg.tier2_model_source,
                device=self._cfg.tier2_device,
            )

            try:
                from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

                self._processor = AutoFeatureExtractor.from_pretrained(
                    self._cfg.tier2_model_source,
                )
                self._model = AutoModelForAudioClassification.from_pretrained(
                    self._cfg.tier2_model_source,
                ).to(self._cfg.tier2_device)

            except Exception as exc:
                raise AntiSpoofError(
                    f"Failed to load Tier 2 neural model "
                    f"'{self._cfg.tier2_model_source}'.",
                    detail=str(exc),
                ) from exc

            logger.info(
                "antispoof.tier2_neural.model.loaded",
                source=self._cfg.tier2_model_source,
            )
            return self._model, self._processor
