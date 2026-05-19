"""Unit tests for the engine abstraction layer."""
from __future__ import annotations

from pathlib import Path

import pytest

from asr_bench.engines.base import ASREngine, Sample
from asr_bench.engines.registry import EngineRegistry, register_engine
from asr_bench.errors import EngineNotFoundError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class _FakeEngine(ASREngine):
    engine_id = "fake_engine"

    def transcribe(self, sample: Sample) -> str:
        return sample.ground_truth.upper()


class _FailingEngine(ASREngine):
    engine_id = "failing_engine"

    def transcribe(self, sample: Sample) -> str:
        raise RuntimeError("simulated engine failure")


# ---------------------------------------------------------------------------
# ABC enforcement
# ---------------------------------------------------------------------------
class TestABCEnforcement:
    def test_empty_engine_id_rejected(self):
        class _Bad(ASREngine):
            engine_id = ""

            def transcribe(self, sample):
                return ""

        with pytest.raises(TypeError):
            _Bad()

    def test_missing_transcribe_rejected(self):
        # Python's own ABC machinery should refuse instantiation.
        class _Incomplete(ASREngine):
            engine_id = "incomplete"

        with pytest.raises(TypeError):
            _Incomplete()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class TestRegistry:
    def test_register_and_create(self):
        register_engine(_FakeEngine)
        engine = EngineRegistry.create("fake_engine")
        assert isinstance(engine, _FakeEngine)
        assert engine.engine_id == "fake_engine"

    def test_create_unknown_raises(self):
        with pytest.raises(EngineNotFoundError):
            EngineRegistry.create("does_not_exist_xyz")

    def test_available_includes_registered(self):
        register_engine(_FakeEngine)
        assert "fake_engine" in EngineRegistry.available()

    def test_unregister(self):
        register_engine(_FakeEngine)
        EngineRegistry.unregister("fake_engine")
        assert "fake_engine" not in EngineRegistry.available()

    def test_register_empty_id_rejected(self):
        class _NoId(ASREngine):
            engine_id = ""

            def transcribe(self, sample):
                return ""

        with pytest.raises(ValueError):
            EngineRegistry.register(_NoId)


# ---------------------------------------------------------------------------
# run() captures errors
# ---------------------------------------------------------------------------
class TestRunWrapper:
    def test_success_path(self, basic_sample):
        engine = _FakeEngine()
        result = engine.run(basic_sample)
        assert result.success is True
        assert result.hypothesis == basic_sample.ground_truth.upper()
        assert result.latency_sec >= 0.0
        assert result.error_message == ""

    def test_failure_is_captured(self, basic_sample):
        engine = _FailingEngine()
        result = engine.run(basic_sample)
        assert result.success is False
        assert "simulated engine failure" in result.error_message
        assert result.hypothesis == ""

    def test_warmup_called_automatically(self, basic_sample):
        called = {"n": 0}

        class _WarmupTracking(ASREngine):
            engine_id = "warmup_tracking"

            def warmup(self):
                called["n"] += 1
                super().warmup()

            def transcribe(self, sample):
                return "ok"

        engine = _WarmupTracking()
        engine.run(basic_sample)
        engine.run(basic_sample)
        assert called["n"] == 1   # only once
