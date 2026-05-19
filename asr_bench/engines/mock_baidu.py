"""Mock implementation of a Baidu-like ASR API.

Used for offline evaluation and as a deterministic CI baseline. Mock
responses live in a JSON fixture indexed by ``sample_id`` — see
``tests/fixtures/mock_responses.json``.

The mock intentionally simulates realistic error patterns documented in
``docs/BADCASE_ANALYSIS.md``:

* Tonal homophones (在线 → 再线)
* Brand misspelling (字节跳动 → 字节抖动)
* Digit/word boundary issues (2024年 → 二零二四年)
* Dialect substitutions on L2_scenarios samples
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from asr_bench.engines.base import ASREngine, Sample
from asr_bench.engines.registry import register_engine
from asr_bench.errors import EngineInitError
from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


@register_engine
class MockBaiduEngine(ASREngine):
    """Mock Baidu ASR — strong on standard Mandarin, weaker on code-switching.

    Args:
        response_file:        Path to a JSON file mapping ``sample_id`` →
                              ``{baidu_result: "...", ...}``.
        simulated_latency_ms: Sleep this many ms in :meth:`transcribe` to
                              mimic a real network call. Set to ``0`` in CI.
        random_seed:          Optional seed for fallback hypothesis generation.
    """

    engine_id = "mock_baidu"
    response_key = "baidu_result"

    def __init__(
        self,
        response_file: str | Path = "tests/fixtures/mock_responses.json",
        simulated_latency_ms: int = 0,
        random_seed: int | None = 42,
        **params: Any,
    ) -> None:
        super().__init__(
            response_file=response_file,
            simulated_latency_ms=simulated_latency_ms,
            random_seed=random_seed,
            **params,
        )
        self.response_file = Path(response_file)
        self.simulated_latency_ms = max(0, int(simulated_latency_ms))
        self._rng = random.Random(random_seed)
        self._responses: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    def warmup(self) -> None:
        if not self.response_file.exists():
            raise EngineInitError(
                f"{type(self).__name__}: response file not found: {self.response_file}"
            )
        try:
            with self.response_file.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except json.JSONDecodeError as exc:
            raise EngineInitError(
                f"{type(self).__name__}: malformed JSON in {self.response_file}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise EngineInitError(
                f"{type(self).__name__}: response file must be a JSON object."
            )
        self._responses = payload
        logger.info(
            "%s loaded %d mock responses from %s",
            type(self).__name__,
            len(self._responses),
            self.response_file,
        )
        super().warmup()

    # ------------------------------------------------------------------
    def transcribe(self, sample: Sample) -> str:
        if self.simulated_latency_ms > 0:
            time.sleep(self.simulated_latency_ms / 1000.0)

        entry = self._responses.get(sample.sample_id)
        if entry is None:
            logger.debug(
                "%s: no mock response for %s, falling back to noisy ground truth",
                type(self).__name__,
                sample.sample_id,
            )
            return self._fallback_noisy(sample.ground_truth)

        hypothesis = entry.get(self.response_key)
        if not isinstance(hypothesis, str):
            return self._fallback_noisy(sample.ground_truth)
        return hypothesis

    # ------------------------------------------------------------------
    def _fallback_noisy(self, ground_truth: str, error_rate: float = 0.03) -> str:
        """Inject a low rate of character-level noise on missing fixtures.

        This keeps the mock useful even when somebody adds a new sample
        without updating the fixture file. The default ``error_rate`` of
        3% roughly matches Baidu's published L1 CER.
        """
        if not ground_truth:
            return ""
        chars = list(ground_truth)
        for i in range(len(chars)):
            if self._rng.random() < error_rate:
                chars[i] = self._rng.choice("的了在是我")
        return "".join(chars)
