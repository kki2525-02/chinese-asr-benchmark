"""Jinja2 single-page HTML reporter.

Produces a self-contained HTML file with:

* Header (benchmark name, timestamp, engines, suites)
* Per-engine summary table
* Per-(engine, scene) heatmap (PNG base64-embedded)
* Optional charts: bar / radar / scatter / boxplot / line
* Per-sample table with collapsible rows for ground truth vs hypothesis

The whole report is one HTML file — no asset directory to ship.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from asr_bench.reports.plotter import ChartPlotter
from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


TEMPLATES_DIR = Path(__file__).parent / "templates"


class HTMLReporter:
    """Jinja2-driven single-page report generator.

    Args:
        templates_dir: Override for the template root. Defaults to the
                       bundled ``asr_bench/reports/templates`` directory.
    """

    def __init__(self, templates_dir: Path | None = None) -> None:
        self.templates_dir = templates_dir or TEMPLATES_DIR
        self.env = Environment(
            loader=FileSystemLoader(str(self.templates_dir)),
            autoescape=select_autoescape(["html", "j2"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.env.filters["pct"] = _filter_pct
        self.env.filters["round2"] = _filter_round2
        self.plotter = ChartPlotter()

    # ------------------------------------------------------------------
    def render_from_dict(self, results: dict[str, Any], output_path: str | Path) -> Path:
        """Render an HTML report from a results dict."""
        charts = self._render_charts(results)
        template = self.env.get_template("report.html.j2")
        html = template.render(
            results=results,
            charts=charts,
            generated_at=results.get("generated_at", ""),
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        logger.info("HTML report written to %s", out)
        return out

    # ------------------------------------------------------------------
    def _render_charts(self, results: dict[str, Any]) -> dict[str, str]:
        summary = results.get("summary", {})
        rows = results.get("rows", [])
        engines = results.get("engines", [])
        metric_names = results.get("metric_names", [])
        accuracy_metrics = [m for m in metric_names if m != "rtf"]
        del engines  # currently unused — placeholder for future per-engine highlighting

        return {
            "bar_cer": self.plotter.bar_cer(
                summary.get("per_engine_scene", {}), metric="cer"
            ),
            "heatmap": self.plotter.heatmap(
                summary.get("per_engine_scene", {}), metric="cer"
            ),
            "radar": self.plotter.radar(
                summary.get("per_engine", {}),
                metrics=[m for m in accuracy_metrics if m in {"cer", "wer_jieba", "mer", "punctuation_acc"}],
            ),
            "scatter_rtf": self.plotter.scatter_rtf(rows),
            "boxplot": self.plotter.boxplot(rows),
        }


# ---------------------------------------------------------------------------
def _filter_pct(value: Any, ndigits: int = 2) -> str:
    """Jinja filter: float → ``"3.14%"`` string. ``None`` → ``"—"``."""
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.{ndigits}f}%"
    except (TypeError, ValueError):
        return "—"


def _filter_round2(value: Any, ndigits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{ndigits}f}"
    except (TypeError, ValueError):
        return "—"
