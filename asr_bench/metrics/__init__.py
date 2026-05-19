"""Metric implementations: accuracy, performance, robustness, aggregation.

Every metric is a pure function. See ``docs/METRICS_GUIDE.md`` for the
mathematical definitions.
"""
from __future__ import annotations

from asr_bench.metrics.accuracy import (
    cer,
    digit_accuracy,
    entity_accuracy,
    mer,
    punctuation_accuracy,
    wer_jieba,
    wer_space,
)
from asr_bench.metrics.aggregator import MetricAggregator, aggregate_results
from asr_bench.metrics.performance import (
    PerformanceTracker,
    first_token_latency,
    real_time_factor,
)
from asr_bench.metrics.robustness import compute_degradation_curve

__all__ = [
    # accuracy
    "cer",
    "wer_jieba",
    "wer_space",
    "mer",
    "punctuation_accuracy",
    "digit_accuracy",
    "entity_accuracy",
    # performance
    "real_time_factor",
    "first_token_latency",
    "PerformanceTracker",
    # robustness
    "compute_degradation_curve",
    # aggregation
    "MetricAggregator",
    "aggregate_results",
]
