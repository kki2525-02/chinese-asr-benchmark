"""Chart generation for benchmark reports.

Each method produces one PNG and returns the base64-encoded bytes so the
HTML reporter can embed it inline (no separate asset files).

Charts implemented:

* :meth:`bar_cer`        — CER per engine, grouped bars by scene
* :meth:`heatmap`        — engine × scene CER heatmap
* :meth:`radar`          — multi-metric radar per engine
* :meth:`scatter_rtf`    — RTF vs CER scatter
* :meth:`boxplot`        — latency distribution boxplot
* :meth:`line_robust`    — degradation curve along an axis

The class is stateless apart from the matplotlib rcParams it sets on
construction; instances are cheap and may be re-created freely.
"""
from __future__ import annotations

import base64
import io
import math
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")          # headless CI / no display

import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from asr_bench.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


class ChartPlotter:
    """matplotlib-backed chart factory."""

    def __init__(self, dpi: int = 110, palette: list[str] | None = None) -> None:
        self.dpi = dpi
        self.palette = palette or [
            "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#14B8A6",
        ]
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",  # ASCII / CJK fallback handled by browsers
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.alpha": 0.25,
            }
        )

    # ------------------------------------------------------------------
    def _to_b64(self, fig: plt.Figure) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # ------------------------------------------------------------------
    # 1) Grouped bar — CER per engine × scene
    # ------------------------------------------------------------------
    def bar_cer(
        self,
        summary_per_engine_scene: dict[str, dict[str, dict[str, float]]],
        metric: str = "cer",
    ) -> str:
        engines: list[str] = []
        scenes: list[str] = []
        for key in summary_per_engine_scene:
            e, s = key.split("::", 1)
            if e not in engines:
                engines.append(e)
            if s not in scenes:
                scenes.append(s)
        if not engines or not scenes:
            return ""

        x = np.arange(len(scenes))
        width = 0.8 / max(1, len(engines))
        fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(scenes)), 4))

        for i, engine in enumerate(engines):
            vals = []
            for s in scenes:
                stats = summary_per_engine_scene.get(f"{engine}::{s}", {}).get(metric)
                vals.append(float(stats["mean"]) if stats else math.nan)
            offset = (i - (len(engines) - 1) / 2) * width
            ax.bar(
                x + offset, vals, width=width,
                label=engine, color=self.palette[i % len(self.palette)],
            )

        ax.set_xticks(x)
        ax.set_xticklabels(scenes, rotation=20, ha="right")
        ax.set_ylabel(f"{metric.upper()} (lower = better)")
        ax.set_title(f"{metric.upper()} by Engine × Scene")
        ax.legend(loc="upper left", frameon=False)
        ax.set_ylim(bottom=0)
        return self._to_b64(fig)

    # ------------------------------------------------------------------
    # 2) Heatmap
    # ------------------------------------------------------------------
    def heatmap(
        self,
        summary_per_engine_scene: dict[str, dict[str, dict[str, float]]],
        metric: str = "cer",
    ) -> str:
        engines: list[str] = sorted({k.split("::", 1)[0] for k in summary_per_engine_scene})
        scenes: list[str] = sorted({k.split("::", 1)[1] for k in summary_per_engine_scene})
        if not engines or not scenes:
            return ""

        grid = np.full((len(engines), len(scenes)), np.nan)
        for i, e in enumerate(engines):
            for j, s in enumerate(scenes):
                stats = summary_per_engine_scene.get(f"{e}::{s}", {}).get(metric)
                if stats:
                    grid[i, j] = float(stats["mean"])

        fig, ax = plt.subplots(figsize=(max(6, 1.0 * len(scenes)), 0.8 + 0.5 * len(engines)))
        im = ax.imshow(grid, aspect="auto", cmap="RdYlGn_r")
        ax.set_xticks(range(len(scenes)))
        ax.set_xticklabels(scenes, rotation=20, ha="right")
        ax.set_yticks(range(len(engines)))
        ax.set_yticklabels(engines)
        ax.set_title(f"{metric.upper()} Heatmap — Engine × Scene")
        for i in range(len(engines)):
            for j in range(len(scenes)):
                v = grid[i, j]
                if not math.isnan(v):
                    ax.text(j, i, f"{v*100:.1f}%", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.7)
        return self._to_b64(fig)

    # ------------------------------------------------------------------
    # 3) Radar — multi-metric per engine
    # ------------------------------------------------------------------
    def radar(
        self,
        summary_per_engine: dict[str, dict[str, dict[str, float]]],
        metrics: list[str],
    ) -> str:
        engines = list(summary_per_engine.keys())
        if not engines or not metrics:
            return ""

        # We display 1 - metric so larger is better on the radar.
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"polar": True})
        for idx, engine in enumerate(engines):
            values = []
            for m in metrics:
                stats = summary_per_engine.get(engine, {}).get(m)
                mean = float(stats["mean"]) if stats else 0.0
                values.append(max(0.0, 1.0 - min(1.0, mean)))
            values += values[:1]
            color = self.palette[idx % len(self.palette)]
            ax.plot(angles, values, color=color, linewidth=2, label=engine)
            ax.fill(angles, values, color=color, alpha=0.15)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title("Engine quality radar (further from centre = better)")
        ax.legend(loc="lower right", bbox_to_anchor=(1.25, 0.0), frameon=False)
        return self._to_b64(fig)

    # ------------------------------------------------------------------
    # 4) Scatter — RTF vs CER
    # ------------------------------------------------------------------
    def scatter_rtf(self, rows: list[dict[str, Any]]) -> str:
        engines: dict[str, list[tuple[float, float]]] = {}
        for r in rows:
            rtf = r.get("rtf")
            cer_val = r.get("cer")
            if rtf is None or cer_val is None:
                continue
            engines.setdefault(r.get("engine_id", "?"), []).append((float(rtf), float(cer_val)))
        if not engines:
            return ""

        fig, ax = plt.subplots(figsize=(6, 4))
        for idx, (engine, pts) in enumerate(engines.items()):
            xs, ys = zip(*pts)
            ax.scatter(
                xs, ys, s=40, alpha=0.7,
                color=self.palette[idx % len(self.palette)],
                label=engine,
            )
        ax.set_xlabel("RTF (lower = faster)")
        ax.set_ylabel("CER (lower = better)")
        ax.set_title("Speed vs Accuracy trade-off")
        ax.legend(frameon=False)
        return self._to_b64(fig)

    # ------------------------------------------------------------------
    # 5) Boxplot — latency per engine
    # ------------------------------------------------------------------
    def boxplot(self, rows: list[dict[str, Any]]) -> str:
        engines: dict[str, list[float]] = {}
        for r in rows:
            latency = r.get("latency_sec")
            if latency is None:
                continue
            engines.setdefault(r.get("engine_id", "?"), []).append(float(latency))
        if not engines:
            return ""

        fig, ax = plt.subplots(figsize=(6, 4))
        labels = list(engines.keys())
        data = [engines[k] for k in labels]
        bp = ax.boxplot(data, labels=labels, patch_artist=True)
        for patch, color in zip(bp["boxes"], self.palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
        ax.set_ylabel("Latency (sec)")
        ax.set_title("Latency distribution per engine")
        return self._to_b64(fig)

    # ------------------------------------------------------------------
    # 6) Line — degradation curve
    # ------------------------------------------------------------------
    def line_robust(
        self,
        curves: Iterable[dict[str, Any]],
        axis_label: str = "perturbation",
    ) -> str:
        curves = list(curves)
        if not curves:
            return ""
        fig, ax = plt.subplots(figsize=(6, 4))
        for idx, curve in enumerate(curves):
            pts = curve.get("points", [])
            if not pts:
                continue
            xs = [p["axis"] for p in pts]
            ys = [p["mean"] for p in pts]
            ax.plot(
                xs, ys, "o-",
                color=self.palette[idx % len(self.palette)],
                label=curve.get("engine_id") or curve.get("metric", "curve"),
            )
        ax.set_xlabel(axis_label)
        ax.set_ylabel("error rate")
        ax.set_title(f"Robustness — degradation along {axis_label}")
        ax.legend(frameon=False)
        return self._to_b64(fig)
