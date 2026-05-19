"""Custom exception hierarchy for ``asr_bench``.

All library-thrown exceptions derive from :class:`ASRBenchError`. This makes
it straightforward for callers to do a single ``except ASRBenchError`` while
still allowing fine-grained handling when needed.
"""
from __future__ import annotations


class ASRBenchError(Exception):
    """Base class for all errors raised by this package."""


class ConfigError(ASRBenchError):
    """Raised when a YAML config is malformed or fails schema validation."""


class EngineNotFoundError(ASRBenchError):
    """Raised when a requested engine id is not present in the registry."""


class EngineInitError(ASRBenchError):
    """Raised when an engine fails to initialise (e.g. missing model file)."""


class EvaluationError(ASRBenchError):
    """Raised when the evaluator encounters an unrecoverable error mid-run."""


class MetricError(ASRBenchError):
    """Raised by metric functions on invalid input (e.g. mismatched lengths)."""


class DataLoadError(ASRBenchError):
    """Raised when a benchmark suite manifest or ground truth file is invalid."""


class CheckpointError(ASRBenchError):
    """Raised on checkpoint I/O failure or version mismatch."""
