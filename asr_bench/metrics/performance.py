"""Performance metrics: RTF, first-token latency, peak memory.

The :class:`PerformanceTracker` is a context manager that wraps a block
and reports wall-clock time + peak RSS on exit::

    with PerformanceTracker() as tracker:
        engine.transcribe(sample)
    print(tracker.elapsed_sec, tracker.peak_memory_mb)

Helper functions :func:`real_time_factor` and :func:`first_token_latency`
operate on numbers and don't need a context.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import psutil

from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------
def real_time_factor(processing_sec: float, audio_duration_sec: float) -> float:
    """Real-Time Factor.

    Formula::

        RTF = processing_time / audio_duration

    * RTF < 1.0 means the engine runs faster than real time (good).
    * RTF == 1.0 means just keeps up.
    * RTF > 1.0 means slower than real time.

    Raises:
        ValueError: If ``audio_duration_sec <= 0``.
    """
    if audio_duration_sec <= 0:
        raise ValueError(
            f"audio_duration_sec must be > 0, got {audio_duration_sec!r}"
        )
    if processing_sec < 0:
        raise ValueError(f"processing_sec must be >= 0, got {processing_sec!r}")
    return processing_sec / audio_duration_sec


def first_token_latency(stream_started: float, first_token_at: float) -> float:
    """Seconds between stream start and first emitted token.

    For non-streaming engines this is the same as ``elapsed_sec``.

    Raises:
        ValueError: If ``first_token_at < stream_started``.
    """
    if first_token_at < stream_started:
        raise ValueError(
            f"first_token_at ({first_token_at}) precedes stream_started "
            f"({stream_started}) — clock skew?"
        )
    return first_token_at - stream_started


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------
@dataclass
class _Snapshot:
    """Memory + time reading at a point in time."""

    wall_sec: float
    rss_mb: float


class PerformanceTracker:
    """Context manager that measures wall-time and peak RSS for a block.

    Sampling note:
        We sample memory at entry and exit and report the max. Continuous
        sampling on a background thread is overkill for benchmarks; for
        long Whisper runs the resolution is sufficient because the peak
        is reached during the decode loop which dominates total time.

    Example::

        with PerformanceTracker() as t:
            engine.run(sample)
        result.peak_memory_mb = t.peak_memory_mb
        result.latency_sec    = t.elapsed_sec
    """

    def __init__(self) -> None:
        self._proc = psutil.Process()
        self._start: _Snapshot | None = None
        self._end: _Snapshot | None = None
        self._peak_mb: float = 0.0

    # ------------------------------------------------------------------
    def __enter__(self) -> "PerformanceTracker":
        self._start = self._snapshot()
        self._peak_mb = self._start.rss_mb
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self._end = self._snapshot()
        self._peak_mb = max(self._peak_mb, self._end.rss_mb)

    # ------------------------------------------------------------------
    def _snapshot(self) -> _Snapshot:
        rss_bytes = self._proc.memory_info().rss
        return _Snapshot(wall_sec=time.perf_counter(), rss_mb=rss_bytes / (1024 * 1024))

    # ------------------------------------------------------------------
    @property
    def elapsed_sec(self) -> float:
        if self._start is None or self._end is None:
            raise RuntimeError("PerformanceTracker has not exited yet.")
        return self._end.wall_sec - self._start.wall_sec

    @property
    def peak_memory_mb(self) -> float:
        if self._start is None:
            raise RuntimeError("PerformanceTracker has not entered yet.")
        return self._peak_mb
