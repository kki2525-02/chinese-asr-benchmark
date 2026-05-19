"""CLI smoke tests using Click's test runner."""
from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from asr_bench.cli import cli


def test_version():
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "asr-bench" in result.output


def test_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output
    assert "report" in result.output
    assert "diff" in result.output


def test_run_smoke(repo_root: Path, tmp_path: Path):
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "run",
            "--config", str(repo_root / "configs" / "quick_smoke.yaml"),
            "--output", str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "latest.json").exists()


def test_run_missing_config(tmp_path: Path):
    runner = CliRunner()
    result = runner.invoke(
        cli, ["run", "--config", str(tmp_path / "nope.yaml")]
    )
    assert result.exit_code != 0  # click usage error


def test_report_regeneration(repo_root: Path, tmp_path: Path):
    runner = CliRunner()
    # First, run a benchmark
    result = runner.invoke(
        cli,
        [
            "run",
            "--config", str(repo_root / "configs" / "quick_smoke.yaml"),
            "--output", str(tmp_path),
        ],
    )
    assert result.exit_code == 0
    input_json = tmp_path / "latest.json"
    target_html = tmp_path / "regenerated.html"

    # Then regenerate the report.
    result = runner.invoke(
        cli,
        ["report", "--input", str(input_json), "--output", str(target_html)],
    )
    assert result.exit_code == 0, result.output
    assert target_html.exists()


def test_diff_command(repo_root: Path, tmp_path: Path):
    runner = CliRunner()
    runner.invoke(
        cli,
        [
            "run",
            "--config", str(repo_root / "configs" / "quick_smoke.yaml"),
            "--output", str(tmp_path),
        ],
    )
    result = runner.invoke(
        cli,
        [
            "diff",
            "--input", str(tmp_path / "latest.json"),
            "--baseline", "mock_baidu",
            "--target", "mock_aliyun",
            "--top", "5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "mock_baidu" in result.output
    assert "mock_aliyun" in result.output
