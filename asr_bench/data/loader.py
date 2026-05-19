"""Load a benchmark suite from disk.

A suite directory must contain:

* ``manifest.csv``     — columns: ``sample_id, audio_path, scene, duration_sec,
                          snr_db, speaker_count, has_punctuation, [extras...]``
* ``ground_truth.json`` — mapping ``sample_id`` →
                          ``{"text": str, "entities": [str], ...}``

We keep the two files separate so ground truth can be revised without
disturbing the audio inventory in version control.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from asr_bench.engines.base import Sample
from asr_bench.errors import DataLoadError
from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
@dataclass
class BenchmarkSuite:
    """An in-memory representation of one suite (L1 / L2 / L3 / ...)."""

    suite_id: str
    root: Path
    samples: list[Sample] = field(default_factory=list)
    entities_by_sample: dict[str, list[str]] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def get_entities(self, sample_id: str) -> list[str]:
        return self.entities_by_sample.get(sample_id, [])


# ---------------------------------------------------------------------------
_REQUIRED_COLUMNS = {"sample_id", "audio_path", "scene", "duration_sec"}


def load_suite(suite_dir: str | Path, suite_id: str | None = None) -> BenchmarkSuite:
    """Load a suite from a directory.

    Args:
        suite_dir: Path that contains ``manifest.csv`` + ``ground_truth.json``.
        suite_id:  Override the suite id. Defaults to the directory name.

    Returns:
        A :class:`BenchmarkSuite` ready to feed the runner.

    Raises:
        DataLoadError: If either file is missing or has missing columns.
    """
    suite_path = Path(suite_dir)
    if not suite_path.is_dir():
        raise DataLoadError(f"Suite directory does not exist: {suite_path}")

    manifest_csv = suite_path / "manifest.csv"
    gt_json = suite_path / "ground_truth.json"

    if not manifest_csv.exists():
        raise DataLoadError(f"manifest.csv missing in {suite_path}")
    if not gt_json.exists():
        raise DataLoadError(f"ground_truth.json missing in {suite_path}")

    # --- ground truth -----------------------------------------------------
    with gt_json.open("r", encoding="utf-8") as fh:
        try:
            gt_payload: dict[str, Any] = json.load(fh)
        except json.JSONDecodeError as exc:
            raise DataLoadError(f"Invalid JSON in {gt_json}: {exc}") from exc

    if not isinstance(gt_payload, dict):
        raise DataLoadError(f"{gt_json}: top-level value must be an object")

    # --- manifest ---------------------------------------------------------
    samples: list[Sample] = []
    entities_by_sample: dict[str, list[str]] = {}

    with manifest_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise DataLoadError(
                f"{manifest_csv}: missing required columns: {sorted(missing)}"
            )
        for row in reader:
            sid = row["sample_id"].strip()
            if not sid:
                continue
            gt_entry = gt_payload.get(sid)
            if gt_entry is None:
                logger.warning("Manifest references %s but no ground truth — skipping.", sid)
                continue
            text = gt_entry.get("text") if isinstance(gt_entry, dict) else str(gt_entry)
            if not text:
                logger.warning("Empty ground truth for %s — skipping.", sid)
                continue

            sample = Sample(
                sample_id=sid,
                audio_path=Path(row["audio_path"]),
                ground_truth=str(text),
                scene=row.get("scene", "普通话") or "普通话",
                duration_sec=_safe_float(row.get("duration_sec"), 0.0),
                snr_db=_safe_float(row.get("snr_db"), 30.0),
                speaker_count=int(_safe_float(row.get("speaker_count"), 1)),
                has_punctuation=str(row.get("has_punctuation", "true")).strip().lower()
                in {"true", "1", "yes"},
                extras={
                    k: v for k, v in row.items()
                    if k not in {
                        "sample_id", "audio_path", "scene", "duration_sec",
                        "snr_db", "speaker_count", "has_punctuation",
                    }
                },
            )
            samples.append(sample)

            if isinstance(gt_entry, dict):
                entities = gt_entry.get("entities") or []
                if isinstance(entities, list):
                    entities_by_sample[sid] = [str(e) for e in entities]

    resolved_id = suite_id or suite_path.name
    logger.info("Loaded suite %s with %d samples from %s", resolved_id, len(samples), suite_path)
    return BenchmarkSuite(
        suite_id=resolved_id,
        root=suite_path,
        samples=samples,
        entities_by_sample=entities_by_sample,
    )


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
