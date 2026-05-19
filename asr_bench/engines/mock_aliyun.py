"""Mock implementation of an Aliyun-like ASR API.

Structurally identical to :mod:`asr_bench.engines.mock_baidu`. Kept as a
separate class (rather than a parameterised one) so that:

1. Each engine has a stable class name in tracebacks and reports;
2. Sub-classing can diverge in the future when real API specifics differ
   (e.g. Aliyun's word-level confidence vs Baidu's segment-level).
"""
from __future__ import annotations

from typing import Any

from asr_bench.engines.mock_baidu import MockBaiduEngine
from asr_bench.engines.registry import register_engine


@register_engine
class MockAliyunEngine(MockBaiduEngine):
    """Mock Aliyun ASR — balanced; slight edge on noisy scenarios.

    Reads the ``aliyun_result`` key from each fixture entry. All other
    behaviour (warmup, latency simulation, fallback noise injection) is
    inherited from :class:`MockBaiduEngine`.
    """

    engine_id = "mock_aliyun"
    response_key = "aliyun_result"

    def __init__(
        self,
        simulated_latency_ms: int = 0,
        random_seed: int | None = 7,
        **params: Any,
    ) -> None:
        super().__init__(
            simulated_latency_ms=simulated_latency_ms,
            random_seed=random_seed,
            **params,
        )
