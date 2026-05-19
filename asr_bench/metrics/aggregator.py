"""Result aggregation — collapses per-sample rows into engine/scene summaries.

The aggregator consumes a flat list of dicts (one per (sample, engine)
pair) and produces:

* ``per_engine``: one row per engine, averaged across all samples.
* ``per_engine_scene``: one row per (engine, scene), averaged.
* ``per_engine_suite``: one row per (engine, suite_id), averaged.

This is the structure that feeds both the JSON report and the plot
generator.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import fmean, stdev
from typing import Any

from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
@dataclass
class MetricAggregator:
    """Mutable accumulator. Add rows; call :meth:`summary` when done."""

    metric_names: list[str] = field(default_factory=list)
    _rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, row: dict[str, Any]) -> None:
        self._rows.append(row)

    def add_many(self, rows: list[dict[str, Any]]) -> None:
        self._rows.extend(rows)

    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return aggregate_results(self._rows, self.metric_names)

    @property
    def rows(self) -> list[dict[str, Any]]:
        return list(self._rows)


# ---------------------------------------------------------------------------
def aggregate_results(
    rows: list[dict[str, Any]],
    metric_names: list[str] | None = None,
) -> dict[str, Any]:
    """Group ``rows`` and average each metric per engine / scene / suite.

    Args:
        rows: Flat list of dicts. Each dict represents one (sample, engine)
              evaluation and should include at minimum:
              ``engine_id``, ``sample_id``, ``scene``, ``suite_id``,
              plus one or more metric keys (``cer``, ``wer_jieba``, ...).
        metric_names: Which keys to treat as metrics. If None, auto-detect
              numeric keys.

    Returns:
        Nested dict suitable for both JSON serialization and HTML
        rendering. See ``docs/ARCHITECTURE.md`` for the schema.
    """
    if not rows:
        return {"per_engine": {}, "per_engine_scene": {}, "per_engine_suite": {}, "n_samples": 0}

    metric_names = metric_names or _autodetect_metrics(rows[0])

    per_engine: dict[str, dict[str, Any]] = defaultdict(lambda: defaultdict(list))
    per_engine_scene: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    per_engine_suite: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for r in rows:
        engine = r.get("engine_id", "<unknown>")
        scene = r.get("scene", "<unscored>")
        suite = r.get("suite_id", "<unscored>")
        for m in metric_names:
            v = r.get(m)
            if v is None or not isinstance(v, (int, float)):
                continue
            per_engine[engine][m].append(float(v))
            per_engine_scene[(engine, scene)][m].append(float(v))
            per_engine_suite[(engine, suite)][m].append(float(v))

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": float("nan"), "stdev": float("nan"), "n": 0}
        return {
            "mean": fmean(vals),
            "stdev": stdev(vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }

    return {
        "per_engine": {
            engine: {m: _stats(vals) for m, vals in metrics.items()}
            for engine, metrics in per_engine.items()
        },
        "per_engine_scene": {
            f"{engine}::{scene}": {m: _stats(vals) for m, vals in metrics.items()}
            for (engine, scene), metrics in per_engine_scene.items()
        },
        "per_engine_suite": {
            f"{engine}::{suite}": {m: _stats(vals) for m, vals in metrics.items()}
            for (engine, suite), metrics in per_engine_suite.items()
        },
        "n_samples": len({r.get("sample_id") for r in rows}),
        "metric_names": list(metric_names),
    }


def _autodetect_metrics(row: dict[str, Any]) -> list[str]:
    skip = {"engine_id", "sample_id", "scene", "suite_id", "ground_truth",
            "hypothesis", "audio_path", "success", "error_message"}
    return [
        k for k, v in row.items()
        if k not in skip and isinstance(v, (int, float))
    ]
