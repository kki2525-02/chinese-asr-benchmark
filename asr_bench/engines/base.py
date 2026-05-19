"""Abstract base for ASR engines.

The design follows three principles:

1. **Stateless per-call** — :meth:`ASREngine.transcribe` receives everything
   it needs as arguments; engines must not rely on globals or thread-local
   state. This keeps the concurrent runner trivial.
2. **Symmetric inputs/outputs** — every engine consumes a :class:`Sample`
   and produces an :class:`EngineResult`. Metric code never has to branch
   on engine type.
3. **Explicit lifecycle** — :meth:`warmup` and :meth:`close` are part of
   the contract so the runner can amortise model load and release resources
   deterministically.

See ``DESIGN_DECISIONS.md`` for the ABC-vs-Protocol discussion.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    """A single benchmark sample.

    Attributes:
        sample_id:      Unique id, e.g. ``L1_001``.
        audio_path:     Path to the audio file (may be virtual for Mock engines).
        ground_truth:   Reference transcription.
        scene:          Scenario tag, e.g. ``普通话`` / ``方言`` / ``中英混合``.
        duration_sec:   Audio length in seconds (used for RTF).
        snr_db:         Signal-to-noise ratio in dB.
        speaker_count:  Number of distinct speakers.
        has_punctuation: Whether ``ground_truth`` contains punctuation.
        extras:         Arbitrary metadata (suite-id, adversarial_type, ...).
    """

    sample_id: str
    audio_path: Path
    ground_truth: str
    scene: str = "普通话"
    duration_sec: float = 0.0
    snr_db: float = 30.0
    speaker_count: int = 1
    has_punctuation: bool = True
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class EngineResult:
    """The output of one engine transcribing one sample.

    Attributes:
        sample_id:           Matches the source :class:`Sample`.
        engine_id:           Engine registry id, e.g. ``whisper``.
        hypothesis:          Engine's transcription. May be empty on failure.
        latency_sec:         Wall-clock seconds for the transcription call.
        first_token_sec:     Time to first token (for streaming engines).
        peak_memory_mb:      Peak RSS observed during the call.
        success:             ``False`` if the engine raised or timed out.
        error_message:       Populated when ``success`` is ``False``.
    """

    sample_id: str
    engine_id: str
    hypothesis: str = ""
    latency_sec: float = 0.0
    first_token_sec: float | None = None
    peak_memory_mb: float | None = None
    success: bool = True
    error_message: str = ""

    @property
    def rtf(self) -> float | None:
        """Real-Time Factor. Requires the caller to know the audio duration."""
        return None  # computed at metric-time when duration is known


# ---------------------------------------------------------------------------
# Abstract engine
# ---------------------------------------------------------------------------
class ASREngine(ABC):
    """Abstract base class for ASR engines.

    Subclasses MUST implement :meth:`transcribe`. They MAY override
    :meth:`warmup` and :meth:`close` to amortise model load / release
    resources. The :meth:`run` method wraps :meth:`transcribe` with timing,
    error capture and basic input validation — subclasses should not need
    to touch it.

    Example::

        class MyEngine(ASREngine):
            engine_id = "my_engine"

            def transcribe(self, sample: Sample) -> str:
                return self._client.recognize(sample.audio_path)

        registry.register(MyEngine)
        engine = registry.get("my_engine")
        result = engine.run(sample)
    """

    #: Subclasses MUST override with a unique string id.
    engine_id: str = ""

    def __init__(self, **params: Any) -> None:
        if not self.engine_id:
            raise TypeError(
                f"{type(self).__name__} must define a non-empty class attribute `engine_id`."
            )
        self.params: dict[str, Any] = dict(params)
        self._warm: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def warmup(self) -> None:
        """Load models, open clients, etc.

        Called once per process before any :meth:`transcribe` call. The
        default implementation is a no-op; subclasses with heavy models
        should override.
        """
        self._warm = True

    def close(self) -> None:
        """Release any resources acquired by :meth:`warmup`.

        Called once per process when the runner shuts down.
        """
        self._warm = False

    # ------------------------------------------------------------------
    # Public entrypoint (concrete)
    # ------------------------------------------------------------------
    def run(self, sample: Sample) -> EngineResult:
        """Time and execute a transcription call, capturing errors safely.

        Args:
            sample: The sample to transcribe.

        Returns:
            An :class:`EngineResult`. ``success`` is ``False`` and
            ``error_message`` is populated if the underlying engine raises.

        Note:
            Subclasses override :meth:`transcribe`, not :meth:`run`.
        """
        if not self._warm:
            self.warmup()

        start = time.perf_counter()
        try:
            hypothesis = self.transcribe(sample)
            elapsed = time.perf_counter() - start
            return EngineResult(
                sample_id=sample.sample_id,
                engine_id=self.engine_id,
                hypothesis=hypothesis,
                latency_sec=elapsed,
                success=True,
            )
        except Exception as exc:  # noqa: BLE001 — engine-side errors are diverse
            elapsed = time.perf_counter() - start
            logger.exception(
                "Engine %s failed on sample %s after %.2fs",
                self.engine_id,
                sample.sample_id,
                elapsed,
            )
            return EngineResult(
                sample_id=sample.sample_id,
                engine_id=self.engine_id,
                hypothesis="",
                latency_sec=elapsed,
                success=False,
                error_message=f"{type(exc).__name__}: {exc}",
            )

    # ------------------------------------------------------------------
    # Abstract
    # ------------------------------------------------------------------
    @abstractmethod
    def transcribe(self, sample: Sample) -> str:
        """Transcribe ``sample`` into a hypothesis string.

        Subclasses MUST implement this method. Raising any exception is
        legal — :meth:`run` will capture it.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Niceties
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover — cosmetic
        return f"<{type(self).__name__} id={self.engine_id!r} warm={self._warm}>"
