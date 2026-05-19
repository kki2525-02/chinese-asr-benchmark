"""Integration tests for the Evaluator + HTML reporter."""
from __future__ import annotations

from pathlib import Path

import pytest

from asr_bench.core.evaluator import Evaluator
from asr_bench.metrics.aggregator import aggregate_results
from asr_bench.reports.html_reporter import HTMLReporter


# ---------------------------------------------------------------------------
class TestEvaluatorRun:
    def test_end_to_end_smoke(self, repo_root: Path, tmp_path: Path):
        evaluator = Evaluator.from_yaml(repo_root / "configs" / "quick_smoke.yaml")
        evaluator.set_output_dir(tmp_path)

        results = evaluator.run(resume=False)
        assert results["benchmark_name"] == "quick_smoke"
        assert set(results["engines"]) == {"mock_baidu", "mock_aliyun"}
        assert results["summary"]["n_samples"] == 15
        # CER must be low for Mock engines on L1
        for engine, stats in results["summary"]["per_engine"].items():
            assert stats["cer"]["mean"] < 0.10, (engine, stats)

    def test_save_report_writes_html_and_json(self, repo_root: Path, tmp_path: Path):
        evaluator = Evaluator.from_yaml(repo_root / "configs" / "quick_smoke.yaml")
        evaluator.set_output_dir(tmp_path)
        results = evaluator.run(resume=False)
        report_path = evaluator.save_report(results)
        assert report_path.exists()
        assert report_path.suffix == ".html"
        assert (tmp_path / "latest.json").exists()


# ---------------------------------------------------------------------------
class TestAggregator:
    def test_empty_input(self):
        assert aggregate_results([])["n_samples"] == 0

    def test_groups_by_engine(self):
        rows = [
            {"sample_id": "L1", "engine_id": "a", "suite_id": "S",
             "scene": "x", "cer": 0.1},
            {"sample_id": "L2", "engine_id": "a", "suite_id": "S",
             "scene": "x", "cer": 0.2},
            {"sample_id": "L1", "engine_id": "b", "suite_id": "S",
             "scene": "x", "cer": 0.05},
        ]
        out = aggregate_results(rows, metric_names=["cer"])
        assert pytest.approx(out["per_engine"]["a"]["cer"]["mean"]) == 0.15
        assert pytest.approx(out["per_engine"]["b"]["cer"]["mean"]) == 0.05
        assert out["per_engine"]["a"]["cer"]["n"] == 2

    def test_per_engine_scene_breakdown(self):
        rows = [
            {"sample_id": "L1", "engine_id": "a", "suite_id": "S",
             "scene": "普通话", "cer": 0.05},
            {"sample_id": "L2", "engine_id": "a", "suite_id": "S",
             "scene": "方言", "cer": 0.20},
        ]
        out = aggregate_results(rows, metric_names=["cer"])
        keys = set(out["per_engine_scene"].keys())
        assert keys == {"a::普通话", "a::方言"}

    def test_autodetect_metrics(self):
        rows = [{"sample_id": "x", "engine_id": "a", "suite_id": "S",
                 "scene": "x", "cer": 0.1, "wer_jieba": 0.15, "rtf": 0.3}]
        out = aggregate_results(rows)
        assert set(out["metric_names"]) >= {"cer", "wer_jieba", "rtf"}


# ---------------------------------------------------------------------------
class TestHTMLReporter:
    def test_render_minimal(self, tmp_path: Path):
        results = {
            "benchmark_name": "unit_test",
            "description": "",
            "generated_at": "2025-01-01T00:00:00Z",
            "engines": ["a", "b"],
            "suites": ["S"],
            "metric_names": ["cer", "rtf"],
            "rows": [
                {"sample_id": "T1", "engine_id": "a", "suite_id": "S",
                 "scene": "x", "ground_truth": "你好",
                 "hypothesis": "你好", "cer": 0.0,
                 "rtf": 0.1, "latency_sec": 0.05},
                {"sample_id": "T1", "engine_id": "b", "suite_id": "S",
                 "scene": "x", "ground_truth": "你好",
                 "hypothesis": "好", "cer": 0.5,
                 "rtf": 0.2, "latency_sec": 0.10},
            ],
            "samples": [
                {"sample_id": "T1", "scene": "x", "suite_id": "S",
                 "ground_truth": "你好",
                 "engines": {
                     "a": {"hypothesis": "你好", "cer": 0.0,
                           "latency_sec": 0.05},
                     "b": {"hypothesis": "好", "cer": 0.5,
                           "latency_sec": 0.10},
                 }},
            ],
            "summary": {
                "per_engine": {
                    "a": {"cer": {"mean": 0.0, "stdev": 0, "n": 1}, "rtf": {"mean": 0.1, "stdev": 0, "n": 1}},
                    "b": {"cer": {"mean": 0.5, "stdev": 0, "n": 1}, "rtf": {"mean": 0.2, "stdev": 0, "n": 1}},
                },
                "per_engine_scene": {
                    "a::x": {"cer": {"mean": 0.0, "stdev": 0, "n": 1}},
                    "b::x": {"cer": {"mean": 0.5, "stdev": 0, "n": 1}},
                },
                "per_engine_suite": {},
                "n_samples": 1,
                "metric_names": ["cer", "rtf"],
            },
        }

        out = tmp_path / "report.html"
        HTMLReporter().render_from_dict(results, out)
        content = out.read_text(encoding="utf-8")
        assert "unit_test" in content
        assert "你好" in content
        # All charts should embed at least one base64 png
        assert "data:image/png;base64" in content

    def test_pct_and_round_filters(self):
        from asr_bench.reports.html_reporter import _filter_pct, _filter_round2

        assert _filter_pct(0.123) == "12.30%"
        assert _filter_pct(None) == "—"
        assert _filter_round2(3.14159) == "3.14"
        assert _filter_round2(None) == "—"
