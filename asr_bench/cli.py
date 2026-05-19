"""Command-line interface for ``chinese-asr-benchmark``.

Three commands are exposed:

* ``asr-bench run``    — execute a benchmark from a YAML config
* ``asr-bench report`` — regenerate a report from a saved JSON result
* ``asr-bench diff``   — compute per-sample differences between two engines

Example::

    $ asr-bench run --config configs/quick_smoke.yaml --output results/smoke
    $ asr-bench report --input results/smoke/results.json
    $ asr-bench diff --input results/smoke/results.json \\
                     --baseline whisper --target mock_baidu
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from asr_bench import __version__
from asr_bench.core.evaluator import Evaluator
from asr_bench.errors import ASRBenchError
from asr_bench.reports.html_reporter import HTMLReporter
from asr_bench.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="asr-bench")
def cli() -> None:
    """chinese-asr-benchmark — Chinese ASR evaluation toolkit."""


# ---------------------------------------------------------------------------
# asr-bench run
# ---------------------------------------------------------------------------
@cli.command("run")
@click.option(
    "--config",
    "-c",
    "config_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to YAML config file.",
)
@click.option(
    "--output",
    "-o",
    "output_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory. Overrides ``output.results_dir`` in config.",
)
@click.option(
    "--resume/--no-resume",
    default=True,
    help="Resume from checkpoint if one exists for this benchmark.",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable DEBUG logging.",
)
def run_cmd(config_path: Path, output_dir: Path | None, resume: bool, verbose: bool) -> None:
    """Run a benchmark from a YAML config."""
    setup_logging(level="DEBUG" if verbose else "INFO")

    try:
        evaluator = Evaluator.from_yaml(config_path)
        if output_dir is not None:
            evaluator.set_output_dir(output_dir)

        results = evaluator.run(resume=resume)
        report_path = evaluator.save_report(results)

        click.secho(
            f"\n✓ Benchmark complete. Report → {report_path}",
            fg="green",
            bold=True,
        )
    except ASRBenchError as exc:
        click.secho(f"✗ {exc.__class__.__name__}: {exc}", fg="red", err=True)
        sys.exit(2)


# ---------------------------------------------------------------------------
# asr-bench report
# ---------------------------------------------------------------------------
@cli.command("report")
@click.option(
    "--input",
    "-i",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a saved results JSON file.",
)
@click.option(
    "--output",
    "-o",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="HTML output path. Defaults to ``<input>.html``.",
)
def report_cmd(input_path: Path, output_path: Path | None) -> None:
    """Regenerate an HTML report from saved results."""
    setup_logging(level="INFO")
    with input_path.open("r", encoding="utf-8") as fh:
        results = json.load(fh)

    target = output_path or input_path.with_suffix(".html")
    reporter = HTMLReporter()
    reporter.render_from_dict(results, target)
    click.secho(f"✓ Report regenerated → {target}", fg="green")


# ---------------------------------------------------------------------------
# asr-bench diff
# ---------------------------------------------------------------------------
@cli.command("diff")
@click.option(
    "--input",
    "-i",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a saved results JSON file.",
)
@click.option("--baseline", required=True, help="Baseline engine id.")
@click.option("--target", required=True, help="Engine to compare against baseline.")
@click.option(
    "--top",
    type=int,
    default=10,
    show_default=True,
    help="Show top-N samples where baseline and target diverge the most.",
)
def diff_cmd(input_path: Path, baseline: str, target: str, top: int) -> None:
    """Compute per-sample differences between two engines."""
    setup_logging(level="INFO")
    with input_path.open("r", encoding="utf-8") as fh:
        results = json.load(fh)

    rows = []
    for sample in results.get("samples", []):
        per_engine = sample.get("engines", {})
        if baseline not in per_engine or target not in per_engine:
            continue
        b_cer = per_engine[baseline].get("cer")
        t_cer = per_engine[target].get("cer")
        if b_cer is None or t_cer is None:
            continue
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "ground_truth": sample.get("ground_truth", ""),
                "baseline_cer": b_cer,
                "target_cer": t_cer,
                "delta": t_cer - b_cer,
            }
        )

    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
    click.echo(f"\nTop {top} divergences ({baseline} → {target}):\n")
    click.echo(f"{'sample_id':<10}  {'Δ CER':>8}   {'base':>6} → {'target':>6}   ground_truth")
    click.echo("-" * 80)
    for r in rows[:top]:
        click.echo(
            f"{r['sample_id']:<10}  {r['delta']*100:+7.2f}%   "
            f"{r['baseline_cer']*100:5.2f}% → {r['target_cer']*100:5.2f}%   "
            f"{r['ground_truth'][:40]}"
        )


if __name__ == "__main__":  # pragma: no cover
    cli()
