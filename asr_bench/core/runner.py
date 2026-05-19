"""Concurrent benchmark runner with checkpoint support.

Design notes:

* Uses :class:`concurrent.futures.ThreadPoolExecutor` rather than
  ProcessPoolExecutor. The bottleneck for mock/HTTP engines is I/O wait,
  not CPU. For local Whisper inference the GIL is released inside
  PyTorch ops so threads still parallelise effectively.
* Each engine is shared across worker threads. Engines must therefore
  be reasonably thread-safe; the mock engines and Whisper are.
* The runner is also responsible for materialising the metric values —
  the engine layer below only knows about hypothesis strings, not CER.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from asr_bench.core.checkpoint import Checkpoint
from asr_bench.engines.base import ASREngine, Sample
from asr_bench.errors import EvaluationError
from asr_bench.metrics.accuracy import (
    cer,
    digit_accuracy,
    entity_accuracy,
    mer,
    punctuation_accuracy,
    wer_jieba,
    wer_space,
)
from asr_bench.metrics.performance import real_time_factor
from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


_ACCURACY_FUNCS: dict[str, Callable[..., float]] = {
    "cer": lambda gt, hyp, **_: cer(gt, hyp),
    "wer_jieba": lambda gt, hyp, **_: wer_jieba(gt, hyp),
    "wer_space": lambda gt, hyp, **_: wer_space(gt, hyp),
    "mer": lambda gt, hyp, **_: mer(gt, hyp),
    "punctuation_acc": lambda gt, hyp, **_: punctuation_accuracy(gt, hyp),
    "digit_acc": lambda gt, hyp, **_: digit_accuracy(gt, hyp),
    "entity_acc": lambda gt, hyp, entities=None, **_: entity_accuracy(entities or [], hyp),
}


@dataclass
class RunnerOptions:
    """Knobs accepted by :meth:`ConcurrentRunner.run`."""

    max_workers: int = 4
    retry_per_sample: int = 1
    fail_fast: bool = False
    accuracy_metrics: list[str] | None = None
    performance_metrics: list[str] | None = None


class ConcurrentRunner:
    """Schedules (sample × engine) jobs across a thread pool.

    Args:
        engines:    Engine instances. ``warmup()`` is called once each.
        checkpoint: Optional :class:`Checkpoint` for resumption.
        save_every: After every ``save_every`` completed rows, flush the
                    checkpoint to disk.
    """

    def __init__(
        self,
        engines: list[ASREngine],
        checkpoint: Checkpoint | None = None,
        save_every: int = 5,
    ) -> None:
        if not engines:
            raise EvaluationError("ConcurrentRunner requires at least one engine.")
        self.engines = engines
        self.checkpoint = checkpoint
        self.save_every = max(1, int(save_every))

    # ------------------------------------------------------------------
    def run(
        self,
        samples: Iterable[Sample],
        options: RunnerOptions,
        *,
        entities_lookup: dict[str, list[str]] | None = None,
        suite_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Execute the benchmark and return per-(sample, engine) rows."""
        samples = list(samples)
        accuracy_metrics = options.accuracy_metrics or ["cer", "wer_jieba"]
        performance_metrics = options.performance_metrics or ["rtf"]

        for engine in self.engines:
            engine.warmup()
        logger.info(
            "Runner ready: %d samples × %d engines, max_workers=%d",
            len(samples),
            len(self.engines),
            options.max_workers,
        )

        rows: list[dict[str, Any]] = []
        if self.checkpoint is not None:
            rows.extend(self.checkpoint.rows())

        jobs: list[tuple[Sample, ASREngine]] = []
        for sample in samples:
            for engine in self.engines:
                if self.checkpoint and self.checkpoint.is_done(sample.sample_id, engine.engine_id):
                    continue
                jobs.append((sample, engine))

        if not jobs:
            logger.info("All %d (sample, engine) pairs already complete.", len(rows))
            return rows

        completed_since_save = 0
        with ThreadPoolExecutor(max_workers=options.max_workers) as pool:
            future_map = {
                pool.submit(
                    self._evaluate_one,
                    sample,
                    engine,
                    options,
                    accuracy_metrics,
                    performance_metrics,
                    suite_id,
                    (entities_lookup or {}).get(sample.sample_id, []),
                ): (sample, engine)
                for sample, engine in jobs
            }

            for future in as_completed(future_map):
                sample, engine = future_map[future]
                try:
                    row = future.result()
                except Exception as exc:  # noqa: BLE001
                    msg = f"Unhandled error on {sample.sample_id}/{engine.engine_id}: {exc}"
                    if options.fail_fast:
                        raise EvaluationError(msg) from exc
                    logger.exception(msg)
                    continue

                rows.append(row)
                if self.checkpoint is not None:
                    self.checkpoint.mark_done(sample.sample_id, engine.engine_id, row)
                    completed_since_save += 1
                    if completed_since_save >= self.save_every:
                        self.checkpoint.save()
                        completed_since_save = 0

        if self.checkpoint is not None and completed_since_save:
            self.checkpoint.save()

        for engine in self.engines:
            engine.close()

        logger.info("Runner finished: %d rows total.", len(rows))
        return rows

    # ------------------------------------------------------------------
    def _evaluate_one(
        self,
        sample: Sample,
        engine: ASREngine,
        options: RunnerOptions,
        accuracy_metrics: list[str],
        performance_metrics: list[str],
        suite_id: str,
        entities: list[str],
    ) -> dict[str, Any]:
        """Run one engine on one sample, retrying on transient failures."""
        last_result = None
        for attempt in range(1 + max(0, options.retry_per_sample)):
            last_result = engine.run(sample)
            if last_result.success:
                break
            logger.warning(
                "Retry %d/%d for %s/%s: %s",
                attempt + 1,
                options.retry_per_sample,
                sample.sample_id,
                engine.engine_id,
                last_result.error_message,
            )

        assert last_result is not None  # nosec — loop runs at least once

        row: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "engine_id": engine.engine_id,
            "suite_id": suite_id,
            "scene": sample.scene,
            "ground_truth": sample.ground_truth,
            "hypothesis": last_result.hypothesis,
            "latency_sec": last_result.latency_sec,
            "success": last_result.success,
            "error_message": last_result.error_message,
        }

        # Accuracy metrics
        for name in accuracy_metrics:
            func = _ACCURACY_FUNCS.get(name)
            if func is None:
                logger.debug("Unknown accuracy metric %r — skipped.", name)
                continue
            try:
                row[name] = func(sample.ground_truth, last_result.hypothesis, entities=entities)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Metric %s failed on %s: %s", name, sample.sample_id, exc)
                row[name] = None

        # Performance metrics
        if "rtf" in performance_metrics and sample.duration_sec > 0:
            try:
                row["rtf"] = real_time_factor(last_result.latency_sec, sample.duration_sec)
            except ValueError:
                row["rtf"] = None
        if "first_token_latency" in performance_metrics:
            row["first_token_latency"] = last_result.first_token_sec
        if "peak_memory_mb" in performance_metrics:
            row["peak_memory_mb"] = last_result.peak_memory_mb

        return row
