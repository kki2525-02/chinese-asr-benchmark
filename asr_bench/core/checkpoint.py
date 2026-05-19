"""JSON-backed checkpoint for benchmark resumption.

A checkpoint stores, for one benchmark run:

* The set of already-completed ``(sample_id, engine_id)`` pairs.
* The full result rows for those pairs, so a resumed run can produce
  a complete report without re-querying engines.

Atomic writes are done via ``tempfile + os.replace`` so a crash mid-write
cannot corrupt the file.

Schema version is bumped whenever the file format changes; mismatched
checkpoints are rejected (or auto-purged with ``purge_on_mismatch=True``).
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from asr_bench.errors import CheckpointError
from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 1


@dataclass
class Checkpoint:
    """File-backed checkpoint for a benchmark run.

    Args:
        path:                 Where the checkpoint JSON lives.
        benchmark_name:       Used to detect mismatched checkpoints.
        purge_on_mismatch:    If True, silently start a new checkpoint when
                              the on-disk version / name doesn't match.

    Example::

        cp = Checkpoint(Path("checkpoints/full.json"), benchmark_name="full")
        cp.load_or_init()
        if cp.is_done(sample_id, engine_id):
            ...
        cp.mark_done(sample_id, engine_id, row)
        cp.save()
    """

    path: Path
    benchmark_name: str = ""
    purge_on_mismatch: bool = False
    _state: dict[str, Any] = field(default_factory=dict)
    _completed_keys: set[tuple[str, str]] = field(default_factory=set)

    # ------------------------------------------------------------------
    def load_or_init(self) -> None:
        """Load the existing checkpoint, or initialise a fresh state."""
        if self.path.exists():
            try:
                with self.path.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
            except json.JSONDecodeError as exc:
                raise CheckpointError(f"Corrupt checkpoint {self.path}: {exc}") from exc

            if not self._is_compatible(payload):
                if self.purge_on_mismatch:
                    logger.warning("Checkpoint %s incompatible — purging.", self.path)
                else:
                    raise CheckpointError(
                        f"Checkpoint {self.path} version/name mismatch "
                        f"(file={payload.get('schema_version')}/"
                        f"{payload.get('benchmark_name')!r}, "
                        f"expected={SCHEMA_VERSION}/{self.benchmark_name!r})."
                    )
            else:
                self._state = payload
                self._completed_keys = {
                    (row["sample_id"], row["engine_id"])
                    for row in payload.get("rows", [])
                }
                logger.info(
                    "Resumed from %s — %d rows already done.",
                    self.path,
                    len(self._completed_keys),
                )
                return

        self._state = {
            "schema_version": SCHEMA_VERSION,
            "benchmark_name": self.benchmark_name,
            "rows": [],
        }
        self._completed_keys = set()

    # ------------------------------------------------------------------
    def is_done(self, sample_id: str, engine_id: str) -> bool:
        return (sample_id, engine_id) in self._completed_keys

    def mark_done(self, sample_id: str, engine_id: str, row: dict[str, Any]) -> None:
        if (sample_id, engine_id) in self._completed_keys:
            return
        self._state.setdefault("rows", []).append(row)
        self._completed_keys.add((sample_id, engine_id))

    def rows(self) -> list[dict[str, Any]]:
        return list(self._state.get("rows", []))

    # ------------------------------------------------------------------
    def save(self) -> None:
        """Atomically persist the current state."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=".cp_", suffix=".json", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                json.dump(self._state, fh, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.path)
        except Exception:
            with _suppress():
                os.unlink(tmp_path)
            raise

    def discard(self) -> None:
        """Delete the checkpoint file from disk if it exists."""
        if self.path.exists():
            self.path.unlink()
        self._state = {}
        self._completed_keys = set()

    # ------------------------------------------------------------------
    def _is_compatible(self, payload: dict[str, Any]) -> bool:
        if payload.get("schema_version") != SCHEMA_VERSION:
            return False
        if self.benchmark_name and payload.get("benchmark_name") != self.benchmark_name:
            return False
        return True


class _suppress:
    """Tiny ``contextlib.suppress`` clone — used to keep the file self-contained."""

    def __enter__(self) -> "_suppress":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:  # noqa: ANN001
        return True
