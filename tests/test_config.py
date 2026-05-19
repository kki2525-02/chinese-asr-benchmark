"""Unit tests for asr_bench.core.config."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from asr_bench.core.config import BenchmarkConfig, _deep_merge, _merge_id_list
from asr_bench.errors import ConfigError


class TestFromYaml:
    def test_loads_quick_smoke(self, repo_root: Path):
        config = BenchmarkConfig.from_yaml(repo_root / "configs" / "quick_smoke.yaml")
        assert config.benchmark.name == "quick_smoke"
        assert len(config.enabled_engines()) == 2
        # quick_smoke disables L2 / L3
        suite_ids = [s.id for s in config.enabled_suites()]
        assert suite_ids == ["L1_basic"]

    def test_loads_full_benchmark(self, repo_root: Path):
        config = BenchmarkConfig.from_yaml(repo_root / "configs" / "full_benchmark.yaml")
        assert config.benchmark.name == "full_benchmark"
        # All three suites should be enabled
        suite_ids = sorted(s.id for s in config.enabled_suites())
        assert suite_ids == ["L1_basic", "L2_scenarios", "L3_adversarial"]
        # Robustness section should be turned on
        assert config.metrics.robustness.enabled is True

    def test_missing_file(self, tmp_path: Path):
        with pytest.raises(ConfigError):
            BenchmarkConfig.from_yaml(tmp_path / "does_not_exist.yaml")

    def test_malformed_yaml(self, tmp_path: Path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("invalid: : : yaml\n  - foo\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            BenchmarkConfig.from_yaml(bad)

    def test_validation_error(self, tmp_path: Path):
        bad = tmp_path / "bad_schema.yaml"
        bad.write_text(
            yaml.safe_dump({"runner": {"max_workers": 0}}),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError):
            BenchmarkConfig.from_yaml(bad)

    def test_base_inheritance(self, tmp_path: Path):
        parent = tmp_path / "parent.yaml"
        parent.write_text(
            yaml.safe_dump({
                "runner": {"max_workers": 8, "retry_per_sample": 3},
                "engines": [
                    {"id": "a", "enabled": True, "params": {"k": 1}},
                    {"id": "b", "enabled": True, "params": {"k": 2}},
                ],
            }),
            encoding="utf-8",
        )
        child = tmp_path / "child.yaml"
        child.write_text(
            f"base: {parent.name}\nrunner:\n  max_workers: 2\nengines:\n  - id: a\n    enabled: false\n",
            encoding="utf-8",
        )
        config = BenchmarkConfig.from_yaml(child)
        assert config.runner.max_workers == 2          # overridden
        assert config.runner.retry_per_sample == 3     # inherited
        engine_a = next(e for e in config.engines if e.id == "a")
        engine_b = next(e for e in config.engines if e.id == "b")
        assert engine_a.enabled is False                # overridden
        assert engine_a.params["k"] == 1                # inherited
        assert engine_b.enabled is True                 # untouched


class TestDeepMerge:
    def test_overlay_wins_for_scalars(self):
        out = _deep_merge({"a": 1, "b": 2}, {"b": 3})
        assert out == {"a": 1, "b": 3}

    def test_recursive(self):
        out = _deep_merge(
            {"runner": {"max_workers": 4, "retry_per_sample": 1}},
            {"runner": {"max_workers": 8}},
        )
        assert out == {"runner": {"max_workers": 8, "retry_per_sample": 1}}

    def test_lists_replaced_when_not_id_dicts(self):
        out = _deep_merge({"x": [1, 2, 3]}, {"x": [9]})
        assert out == {"x": [9]}

    def test_id_keyed_list_merge(self):
        out = _merge_id_list(
            [{"id": "a", "v": 1}, {"id": "b", "v": 2}],
            [{"id": "a", "v": 99}, {"id": "c", "v": 3}],
        )
        by_id = {item["id"]: item for item in out}
        assert by_id["a"]["v"] == 99
        assert by_id["b"]["v"] == 2
        assert by_id["c"]["v"] == 3


class TestHelpers:
    def test_all_metric_names(self):
        config = BenchmarkConfig.model_validate({
            "metrics": {"accuracy": ["cer"], "performance": ["rtf"]},
        })
        assert config.all_metric_names() == ["cer", "rtf"]

    def test_enabled_engines_filters(self):
        config = BenchmarkConfig.model_validate({
            "engines": [
                {"id": "a", "enabled": True},
                {"id": "b", "enabled": False},
            ],
        })
        ids = [e.id for e in config.enabled_engines()]
        assert ids == ["a"]
