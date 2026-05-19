"""chinese-asr-benchmark — multi-dimensional Chinese ASR evaluation framework.

Public API (intended for ``from asr_bench import ...`` usage):

* :class:`Evaluator`      — top-level orchestrator, built from YAML.
* :class:`EngineRegistry` — registry / factory for ASR engines.
* :class:`ASREngine`      — abstract base class for new engines.
* :class:`Sample`         — single evaluation sample dataclass.
* :class:`EngineResult`   — per-sample transcription result.

Custom exceptions are exposed from :mod:`asr_bench.errors` and re-exported
from this module for convenience.
"""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = [
    "__version__",
    # Core
    "Evaluator",
    "EngineRegistry",
    "register_engine",
    # Models
    "ASREngine",
    "EngineResult",
    "Sample",
    # Errors
    "ASRBenchError",
    "ConfigError",
    "EngineNotFoundError",
    "EvaluationError",
]

from asr_bench.core.evaluator import Evaluator
from asr_bench.engines.base import ASREngine, EngineResult, Sample
from asr_bench.engines.registry import EngineRegistry, register_engine
from asr_bench.errors import (
    ASRBenchError,
    ConfigError,
    EngineNotFoundError,
    EvaluationError,
)
