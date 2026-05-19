"""Unit tests for asr_bench.metrics.performance."""
from __future__ import annotations

import time

import pytest

from asr_bench.metrics.performance import (
    PerformanceTracker,
    first_token_latency,
    real_time_factor,
)


class TestRealTimeFactor:
    def test_basic(self):
        assert real_time_factor(2.0, 4.0) == pytest.approx(0.5)

    def test_zero_processing_time(self):
        assert real_time_factor(0.0, 10.0) == 0.0

    def test_negative_processing_raises(self):
        with pytest.raises(ValueError):
            real_time_factor(-1.0, 5.0)

    def test_zero_duration_raises(self):
        with pytest.raises(ValueError):
            real_time_factor(1.0, 0.0)

    def test_above_one(self):
        """RTF > 1.0 means slower than real time — still valid."""
        assert real_time_factor(5.0, 2.0) == pytest.approx(2.5)


class TestFirstTokenLatency:
    def test_basic(self):
        assert first_token_latency(0.0, 1.5) == pytest.approx(1.5)

    def test_inverted_raises(self):
        with pytest.raises(ValueError):
            first_token_latency(2.0, 1.0)


class TestPerformanceTracker:
    def test_measures_elapsed(self):
        with PerformanceTracker() as t:
            time.sleep(0.05)
        assert t.elapsed_sec >= 0.04
        assert t.elapsed_sec < 1.0

    def test_peak_memory_positive(self):
        with PerformanceTracker() as t:
            _ = [0] * 1000
        assert t.peak_memory_mb > 0

    def test_access_before_enter_raises(self):
        t = PerformanceTracker()
        with pytest.raises(RuntimeError):
            _ = t.peak_memory_mb

    def test_access_elapsed_before_exit_raises(self):
        t = PerformanceTracker()
        t.__enter__()
        with pytest.raises(RuntimeError):
            _ = t.elapsed_sec
        t.__exit__(None, None, None)
