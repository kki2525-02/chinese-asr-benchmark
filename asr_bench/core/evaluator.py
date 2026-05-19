"""Top-level orchestrator.

The :class:`Evaluator` glues together:

* :class:`BenchmarkConfig` (YAML config)
* :class:`BenchmarkSuite` (test data)
* :class:`ASREngine` instances (built via :class:`EngineRegistry`)
* :class:`ConcurrentRunner` (execution + checkpoint)
* :class:`MetricAggregator` (summaries)
* :class:`HTMLReporter` (final report)

Typical entry point::

    evaluator = Evaluator.from_yaml("configs/quick_smoke.yaml")
    results = evaluator.run()
    evaluator.save_report(results)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from asr_bench.core.checkpoint import Checkpoint
from asr_bench.core.config import BenchmarkConfig
from asr_bench.core.runner import ConcurrentRunner, RunnerOptions
from asr_bench.data.loader import BenchmarkSuite, load_suite
from asr_bench.engines.base import ASREngine
from asr_bench.engines.registry import EngineRegistry
from asr_bench.errors import EvaluationError
from asr_bench.metrics.aggregator import aggregate_results
from asr_bench.reports.html_reporter import HTMLReporter
from asr_bench.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


class Evaluator:
    """High-level evaluation orchestrator.

    Args:
        config:        Pre-validated :class:`BenchmarkConfig`.
        output_dir:    Override for ``config.output.results_dir``. Optional.
    """

    def __init__(self, config: BenchmarkConfig, output_dir: Path | None = None) -> None:
        self.config = config
        self.output_dir = output_dir or Path(config.output.results_dir)
        self.reports_dir = Path(config.output.reports_dir)
        setup_logging(level=config.logging.level, log_file=config.logging.file)

    # ------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Evaluator":
        config = BenchmarkConfig.from_yaml(path)
        return cls(config)

    def set_output_dir(self, output_dir: Path) -> None:
        """Override the output directory after construction (CLI uses this)."""
        self.output_dir = Path(output_dir)
        self.reports_dir = Path(output_dir)

    # ------------------------------------------------------------------
    def run(self, *, resume: bool = True) -> dict[str, Any]:
        """Run the full benchmark; return the JSON-serializable result dict."""
        # 1) Build engines
        engines = self._build_engines()
        if not engines:
            raise EvaluationError("No enabled engines in config.")

        # 2) Load all enabled suites
        suites = self._load_suites()
        if not suites:
            raise EvaluationError("No enabled suites in config.")

        # 3) Checkpoint
        cp = self._make_checkpoint(resume=resume)
        if cp is not None:
            cp.load_or_init()

        # 4) Run
        runner = ConcurrentRunner(
            engines=engines,
            checkpoint=cp,
            save_every=self.config.runner.checkpoint.save_every,
        )
        options = RunnerOptions(
            max_workers=self.config.runner.max_workers,
            retry_per_sample=self.config.runner.retry_per_sample,
            fail_fast=self.config.runner.fail_fast,
            accuracy_metrics=list(self.config.metrics.accuracy),
            performance_metrics=list(self.config.metrics.performance),
        )

        all_rows: list[dict[str, Any]] = []
        for suite in suites:
            logger.info("=== Suite: %s (%d samples) ===", suite.suite_id, len(suite))
            rows = runner.run(
                samples=suite.samples,
                options=options,
                entities_lookup=suite.entities_by_sample,
                suite_id=suite.suite_id,
            )
            all_rows.extend(rows)

        # 5) Aggregate
        summary = aggregate_results(all_rows, self.config.all_metric_names())

        # 6) Bundle
        bundle: dict[str, Any] = {
            "benchmark_name": self.config.benchmark.name,
            "description": self.config.benchmark.description,
            "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "engines": [e.engine_id for e in engines],
            "suites": [s.suite_id for s in suites],
            "metric_names": self.config.all_metric_names(),
            "samples": _group_rows_by_sample(all_rows),
            "rows": all_rows,
            "summary": summary,
        }
        return bundle

    # ------------------------------------------------------------------
    def save_report(
        self,
        results: dict[str, Any],
        report_path: str | Path | None = None,
    ) -> Path:
        """Persist JSON results + HTML report. Returns the HTML path."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        json_path = self.output_dir / f"run_{timestamp}.json"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
        # Also keep a stable pointer for ``asr-bench report --input results/latest.json``.
        latest_path = self.output_dir / "latest.json"
        with latest_path.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)

        html_path = Path(report_path) if report_path else (self.reports_dir / f"run_{timestamp}.html")
        reporter = HTMLReporter()
        reporter.render_from_dict(results, html_path)
        return html_path

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _build_engines(self) -> list[ASREngine]:
        out: list[ASREngine] = []
        for entry in self.config.enabled_engines():
            engine = EngineRegistry.create(entry.id, **entry.params)
            out.append(engine)
            logger.debug("Built engine %s with params=%s", entry.id, entry.params)
        return out

    def _load_suites(self) -> list[BenchmarkSuite]:
        out: list[BenchmarkSuite] = []
        for entry in self.config.enabled_suites():
            if not entry.path:
                logger.warning("Suite %s has no `path` — skipped.", entry.id)
                continue
            out.append(load_suite(entry.path, suite_id=entry.id))
        return out

    def _make_checkpoint(self, *, resume: bool) -> Checkpoint | None:
        cfg = self.config.runner.checkpoint
        if not cfg.enabled:
            return None
        cp = Checkpoint(
            path=Path(cfg.path),
            benchmark_name=self.config.benchmark.name,
            purge_on_mismatch=not resume,
        )
        if not resume and cp.path.exists():
            logger.info("--no-resume: discarding existing checkpoint %s", cp.path)
            cp.discard()
        return cp


# ---------------------------------------------------------------------------
def _group_rows_by_sample(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pivot flat rows into a per-sample structure for the HTML report."""
    by_sample: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = r["sample_id"]
        entry = by_sample.setdefault(
            sid,
            {
                "sample_id": sid,
                "scene": r.get("scene"),
                "suite_id": r.get("suite_id"),
                "ground_truth": r.get("ground_truth", ""),
                "engines": {},
            },
        )
        entry["engines"][r["engine_id"]] = {
            k: v for k, v in r.items()
            if k not in {"sample_id", "engine_id", "suite_id", "scene", "ground_truth"}
        }
    return list(by_sample.values())
