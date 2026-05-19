"""L1 / L2 / L3 tier splitting helpers.

The library does not enforce a particular split — users can ship suites
in their own structure. These helpers exist for callers who want to
classify samples post-hoc, e.g. when ingesting a third-party manifest
that does not already follow the naming convention.
"""
from __future__ import annotations

from collections import defaultdict

from asr_bench.engines.base import Sample


def split_by_level(samples: list[Sample]) -> dict[str, list[Sample]]:
    """Group samples by the ``L1`` / ``L2`` / ``L3`` prefix of ``sample_id``.

    Args:
        samples: A flat list of samples.

    Returns:
        A dict like ``{"L1": [...], "L2": [...], "L3": [...]}``. Levels
        with no samples are omitted. Samples whose id does not match any
        of the recognised prefixes go into the ``"unknown"`` bucket.
    """
    out: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        prefix = s.sample_id.split("_", 1)[0] if "_" in s.sample_id else s.sample_id
        if prefix in ("L1", "L2", "L3"):
            out[prefix].append(s)
        else:
            out["unknown"].append(s)
    return dict(out)


def split_by_scene(samples: list[Sample]) -> dict[str, list[Sample]]:
    """Group by the ``scene`` attribute (普通话 / 方言 / 中英混合 / ...)."""
    out: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        out[s.scene].append(s)
    return dict(out)
