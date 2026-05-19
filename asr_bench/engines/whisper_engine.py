"""Whisper engine — open-source baseline.

Wraps ``openai-whisper``'s Python API. Deliberately CPU-only by default,
because the benchmark must run on any laptop in CI. Users with a GPU can
pass ``device="cuda"``.

Note:
    This module is imported lazily from the registry so the rest of the
    package does not depend on ``openai-whisper`` at import time.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from asr_bench.engines.base import ASREngine, Sample
from asr_bench.engines.registry import register_engine
from asr_bench.errors import EngineInitError
from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


@register_engine
class WhisperEngine(ASREngine):
    """OpenAI Whisper engine, CPU-friendly defaults.

    Args:
        model_size: ``tiny`` / ``base`` / ``small`` / ``medium`` / ``large``.
                    Use ``base`` for CI/demo, ``small`` or ``medium`` for
                    serious evaluations.
        language:   Forced source language code. ``"zh"`` for Mandarin.
                    Set to ``None`` for auto-detection.
        device:     ``"cpu"`` or ``"cuda"``. Defaults to ``"cpu"``.
        beam_size:  Whisper decoder beam size. Larger = slower, slightly
                    better accuracy. 1 is fastest.
    """

    engine_id = "whisper"

    def __init__(
        self,
        model_size: str = "base",
        language: str | None = "zh",
        device: str = "cpu",
        beam_size: int = 1,
        **params: Any,
    ) -> None:
        super().__init__(
            model_size=model_size,
            language=language,
            device=device,
            beam_size=beam_size,
            **params,
        )
        self.model_size = model_size
        self.language = language
        self.device = device
        self.beam_size = int(beam_size)
        self._model: Any = None

    # ------------------------------------------------------------------
    def warmup(self) -> None:
        try:
            import whisper  # type: ignore[import-not-found]
        except ImportError as exc:
            raise EngineInitError(
                "WhisperEngine requires the `openai-whisper` package. "
                "Install with: pip install 'chinese-asr-benchmark[whisper]'"
            ) from exc

        logger.info("Loading Whisper model: size=%s device=%s", self.model_size, self.device)
        self._model = whisper.load_model(self.model_size, device=self.device)
        super().warmup()

    def close(self) -> None:
        self._model = None
        super().close()

    # ------------------------------------------------------------------
    def transcribe(self, sample: Sample) -> str:
        if self._model is None:
            raise EngineInitError("WhisperEngine: model not loaded — did warmup() run?")

        audio_path = Path(sample.audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.debug("Whisper transcribing %s (%s)", sample.sample_id, audio_path)

        # OMP_NUM_THREADS hint: prevent oversubscription when the runner
        # already provides process-level parallelism.
        os.environ.setdefault("OMP_NUM_THREADS", "1")

        result = self._model.transcribe(
            str(audio_path),
            language=self.language,
            beam_size=self.beam_size,
            fp16=False,                      # CPU does not support fp16
            verbose=False,
        )
        return str(result.get("text", "")).strip()
