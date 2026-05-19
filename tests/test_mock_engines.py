"""Unit tests for the Mock Baidu / Aliyun engines and the full pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from asr_bench.core.checkpoint import Checkpoint
from asr_bench.core.runner import ConcurrentRunner, RunnerOptions
from asr_bench.data.loader import load_suite
from asr_bench.engines.mock_aliyun import MockAliyunEngine
from asr_bench.engines.mock_baidu import MockBaiduEngine
from asr_bench.engines.registry import EngineRegistry
from asr_bench.errors import EngineInitError


# ---------------------------------------------------------------------------
class TestMockBaiduEngine:
    def test_warmup_loads_fixture(self, mock_responses_path: Path):
        engine = MockBaiduEngine(response_file=mock_responses_path)
        engine.warmup()
        assert "L1_001" in engine._responses

    def test_warmup_missing_file_raises(self, tmp_path: Path):
        engine = MockBaiduEngine(response_file=tmp_path / "nope.json")
        with pytest.raises(EngineInitError):
            engine.warmup()

    def test_warmup_malformed_json_raises(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("{ invalid json", encoding="utf-8")
        engine = MockBaiduEngine(response_file=bad)
        with pytest.raises(EngineInitError):
            engine.warmup()

    def test_returns_fixture_response(self, mock_responses_path, basic_sample):
        engine = MockBaiduEngine(response_file=mock_responses_path)
        # Force a sample that exists in the fixture
        from asr_bench.engines.base import Sample
        sample = Sample(
            sample_id="L1_001",
            audio_path=Path("/tmp/x"),
            ground_truth="明天下午三点在第二会议室开会讨论第四季度的预算安排。",
        )
        result = engine.run(sample)
        assert result.success
        assert "明天下午三点" in result.hypothesis

    def test_fallback_for_missing_sample(self, mock_responses_path, basic_sample):
        engine = MockBaiduEngine(response_file=mock_responses_path)
        result = engine.run(basic_sample)   # ID not in fixture
        assert result.success
        assert result.hypothesis    # non-empty


# ---------------------------------------------------------------------------
class TestMockAliyunEngine:
    def test_uses_aliyun_key(self, mock_responses_path):
        engine = MockAliyunEngine(response_file=mock_responses_path)
        engine.warmup()
        assert engine.response_key == "aliyun_result"


# ---------------------------------------------------------------------------
class TestEndToEnd:
    def test_runner_on_real_suite(self, repo_root: Path, mock_responses_path: Path):
        suite = load_suite(repo_root / "benchmarks" / "L1_basic")
        engines = [
            MockBaiduEngine(response_file=mock_responses_path),
            MockAliyunEngine(response_file=mock_responses_path),
        ]
        runner = ConcurrentRunner(engines=engines)
        rows = runner.run(
            samples=suite.samples,
            options=RunnerOptions(
                max_workers=2,
                accuracy_metrics=["cer", "wer_jieba"],
                performance_metrics=["rtf"],
            ),
            suite_id="L1_basic",
        )
        # 15 samples × 2 engines
        assert len(rows) == 15 * 2
        # CER for mock baidu on L1 should be very low.
        baidu_cer = [r["cer"] for r in rows if r["engine_id"] == "mock_baidu"]
        assert sum(baidu_cer) / len(baidu_cer) < 0.10

    def test_checkpoint_resume(
        self,
        repo_root: Path,
        mock_responses_path: Path,
        tmp_path: Path,
    ):
        suite = load_suite(repo_root / "benchmarks" / "L1_basic")
        cp_path = tmp_path / "cp.json"

        # First run: do everything
        cp = Checkpoint(cp_path, benchmark_name="test")
        cp.load_or_init()
        runner = ConcurrentRunner(
            engines=[MockBaiduEngine(response_file=mock_responses_path)],
            checkpoint=cp,
            save_every=1,
        )
        rows1 = runner.run(
            samples=suite.samples[:3],
            options=RunnerOptions(max_workers=1, accuracy_metrics=["cer"]),
            suite_id="L1_basic",
        )
        assert len(rows1) == 3
        cp.save()

        # Second run: cp already has rows; runner should see them as done
        cp2 = Checkpoint(cp_path, benchmark_name="test")
        cp2.load_or_init()
        assert cp2.is_done("L1_001", "mock_baidu")
        runner2 = ConcurrentRunner(
            engines=[MockBaiduEngine(response_file=mock_responses_path)],
            checkpoint=cp2,
        )
        rows2 = runner2.run(
            samples=suite.samples[:3],
            options=RunnerOptions(max_workers=1, accuracy_metrics=["cer"]),
            suite_id="L1_basic",
        )
        assert len(rows2) == 3   # all previously-done rows re-emerge
