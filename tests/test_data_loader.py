"""Unit tests for asr_bench.data.loader and splitter."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from asr_bench.data.loader import load_suite
from asr_bench.data.splitter import split_by_level, split_by_scene
from asr_bench.engines.base import Sample
from asr_bench.errors import DataLoadError


def _write_suite(root: Path, manifest_rows: list[dict], ground_truth: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.csv"
    cols = list(manifest_rows[0].keys())
    with manifest.open("w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for row in manifest_rows:
            fh.write(",".join(str(row[c]) for c in cols) + "\n")
    with (root / "ground_truth.json").open("w", encoding="utf-8") as fh:
        json.dump(ground_truth, fh, ensure_ascii=False)
    return root


# ---------------------------------------------------------------------------
class TestLoader:
    def test_loads_ships_with_l1(self, repo_root: Path):
        suite = load_suite(repo_root / "benchmarks" / "L1_basic")
        assert len(suite) == 15
        assert all(isinstance(s, Sample) for s in suite)
        assert suite.suite_id == "L1_basic"

    def test_loads_l2(self, repo_root: Path):
        suite = load_suite(repo_root / "benchmarks" / "L2_scenarios")
        assert len(suite) == 15
        scenes = {s.scene for s in suite}
        assert "中英混合" in scenes
        assert "方言口音" in scenes

    def test_missing_directory_raises(self, tmp_path: Path):
        with pytest.raises(DataLoadError):
            load_suite(tmp_path / "nope")

    def test_missing_manifest_raises(self, tmp_path: Path):
        (tmp_path / "ground_truth.json").write_text("{}", encoding="utf-8")
        with pytest.raises(DataLoadError):
            load_suite(tmp_path)

    def test_missing_gt_raises(self, tmp_path: Path):
        (tmp_path / "manifest.csv").write_text(
            "sample_id,audio_path,scene,duration_sec\nA,a.wav,普通话,5.0\n",
            encoding="utf-8",
        )
        with pytest.raises(DataLoadError):
            load_suite(tmp_path)

    def test_missing_required_column_raises(self, tmp_path: Path):
        (tmp_path / "manifest.csv").write_text(
            "sample_id,audio_path\nA,a.wav\n", encoding="utf-8"
        )
        (tmp_path / "ground_truth.json").write_text(
            '{"A":{"text":"x"}}', encoding="utf-8"
        )
        with pytest.raises(DataLoadError):
            load_suite(tmp_path)

    def test_skips_sample_without_ground_truth(self, tmp_path: Path):
        _write_suite(
            tmp_path,
            manifest_rows=[
                {"sample_id": "A", "audio_path": "a.wav", "scene": "x", "duration_sec": "1"},
                {"sample_id": "B", "audio_path": "b.wav", "scene": "x", "duration_sec": "1"},
            ],
            ground_truth={"A": {"text": "hello"}},
        )
        suite = load_suite(tmp_path)
        assert len(suite) == 1
        assert suite.samples[0].sample_id == "A"


# ---------------------------------------------------------------------------
class TestSplitter:
    def _make(self, ids: list[str], scenes: list[str] | None = None) -> list[Sample]:
        scenes = scenes or ["普通话"] * len(ids)
        return [
            Sample(sample_id=i, audio_path=Path("x"), ground_truth="x", scene=s)
            for i, s in zip(ids, scenes)
        ]

    def test_split_by_level(self):
        samples = self._make(["L1_001", "L1_002", "L2_001", "L3_001", "foo"])
        out = split_by_level(samples)
        assert {"L1", "L2", "L3", "unknown"} == set(out.keys())
        assert len(out["L1"]) == 2

    def test_split_by_scene(self):
        samples = self._make(
            ["a", "b", "c"], scenes=["普通话", "方言", "普通话"]
        )
        out = split_by_scene(samples)
        assert len(out["普通话"]) == 2
        assert len(out["方言"]) == 1
