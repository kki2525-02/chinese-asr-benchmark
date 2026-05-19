"""Engine abstraction layer.

Importing this module has the side effect of registering all built-in
engines via the ``@register_engine`` decorator. New engines can be added by
subclassing :class:`ASREngine` and applying the decorator — no central
modification is required.
"""
from __future__ import annotations

from asr_bench.engines.base import ASREngine, EngineResult, Sample
from asr_bench.engines.mock_aliyun import MockAliyunEngine
from asr_bench.engines.mock_baidu import MockBaiduEngine
from asr_bench.engines.registry import EngineRegistry, register_engine

# WhisperEngine is imported lazily inside the registry to avoid the
# ``openai-whisper`` hard dependency at import time. See whisper_engine.py.

__all__ = [
    "ASREngine",
    "EngineResult",
    "Sample",
    "EngineRegistry",
    "register_engine",
    "MockBaiduEngine",
    "MockAliyunEngine",
]
