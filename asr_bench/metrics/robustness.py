"""Robustness metrics — how accuracy degrades under perturbations.

Robustness is not a single number; it is a *curve*. The library produces
one (perturbation_value, metric_value) point per condition and lets the
caller plot or fit. :func:`compute_degradation_curve` is a small helper
that organises raw per-sample results into such curves.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import fmean, median


@dataclass
class DegradationCurve:
    """A single robustness curve along one axis (e.g. SNR).

    Attributes:
        axis_name:  Human label for the perturbation axis ("snr_db", ...).
        axis_unit:  Optional unit (e.g. "dB"), used in plot labels.
        metric:     Name of the metric being tracked ("cer", "wer_jieba").
        points:     Sorted list of (axis_value, mean_metric, median_metric, n).
    """

    axis_name: str
    metric: str
    points: list[tuple[float, float, float, int]] = field(default_factory=list)
    axis_unit: str = ""

    def to_dict(self) -> dict:
        return {
            "axis_name": self.axis_name,
            "axis_unit": self.axis_unit,
            "metric": self.metric,
            "points": [
                {"axis": x, "mean": mean, "median": med, "n": n}
                for x, mean, med, n in self.points
            ],
        }


def compute_degradation_curve(
    samples: list[dict],
    axis_field: str,
    metric_field: str = "cer",
    axis_unit: str = "",
) -> DegradationCurve:
    """Group per-sample results by ``axis_field`` and produce a curve.

    Args:
        samples:      Each dict must contain ``axis_field`` and ``metric_field``.
                      Samples missing either are skipped.
        axis_field:   The perturbation axis (e.g. ``"snr_db"``, ``"speed_factor"``).
        metric_field: The metric to track. Defaults to CER.
        axis_unit:    Optional unit string for plot labels.

    Returns:
        A :class:`DegradationCurve` with the axis values sorted ascending.
        Empty if no usable samples were found — caller decides how to
        react (warn, skip, raise).
    """
    bucket: dict[float, list[float]] = defaultdict(list)
    for s in samples:
        if axis_field not in s or metric_field not in s:
            continue
        try:
            bucket[float(s[axis_field])].append(float(s[metric_field]))
        except (TypeError, ValueError):
            continue

    points = sorted(
        (
            (x, fmean(values), median(values), len(values))
            for x, values in bucket.items()
        ),
        key=lambda row: row[0],
    )
    return DegradationCurve(
        axis_name=axis_field,
        axis_unit=axis_unit,
        metric=metric_field,
        points=points,
    )
