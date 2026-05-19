"""Structured logging helpers.

We avoid the global ``logging.basicConfig`` foot-gun by routing all
calls through :func:`setup_logging` and :func:`get_logger`. This way:

* Library users importing ``asr_bench`` never trigger log output until
  ``setup_logging`` is called (e.g. by the CLI / Evaluator).
* The same call can be made multiple times idempotently — useful when
  Evaluator is created inside a notebook.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_DEFAULT_FORMAT = "[%(asctime)s] %(levelname)-5s %(name)s — %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"
_INITIALISED = False


def setup_logging(
    level: str | int = "INFO",
    log_file: str | Path | None = None,
    fmt: str = _DEFAULT_FORMAT,
) -> None:
    """Initialise the root logger.

    Args:
        level:    Log level name or numeric value.
        log_file: Optional path to also tee logs to disk.
        fmt:      ``logging``-style format string.
    """
    global _INITIALISED

    if isinstance(level, str):
        level = level.upper()

    root = logging.getLogger()
    root.setLevel(level)

    formatter = logging.Formatter(fmt, datefmt=_DEFAULT_DATEFMT)

    # Detach old handlers so repeated calls don't multiply output.
    for h in list(root.handlers):
        root.removeHandler(h)

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    _INITIALISED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger. No-op if :func:`setup_logging` hasn't run."""
    return logging.getLogger(name)
