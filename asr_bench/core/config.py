"""Pydantic schemas for the YAML benchmark config.

Using pydantic gets us:

1. Single-source-of-truth for required fields with friendly error messages.
2. Free type coercion (``"4"`` → ``int(4)``).
3. ``.model_dump()`` for JSON serialization into the result file.

The ``base:`` directive supports shallow file inheritance — referenced files
are loaded first and the current file is overlaid on top.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from asr_bench.errors import ConfigError


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------
class SuiteConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    path: str | None = None
    enabled: bool = True


class EngineConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class RobustnessConfig(BaseModel):
    enabled: bool = False
    snr_db: list[float] = Field(default_factory=list)
    speed_factors: list[float] = Field(default_factory=list)
    sample_rates: list[int] = Field(default_factory=list)


class MetricsConfig(BaseModel):
    accuracy: list[str] = Field(default_factory=lambda: ["cer", "wer_jieba"])
    performance: list[str] = Field(default_factory=lambda: ["rtf"])
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)


class CheckpointConfig(BaseModel):
    enabled: bool = True
    path: str = "checkpoints/default.json"
    save_every: int = 5


class RunnerConfig(BaseModel):
    max_workers: int = 4
    retry_per_sample: int = 1
    fail_fast: bool = False
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)

    @field_validator("max_workers")
    @classmethod
    def _positive_workers(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_workers must be >= 1")
        return v


class OutputConfig(BaseModel):
    results_dir: str = "results"
    reports_dir: str = "reports"
    formats: list[str] = Field(default_factory=lambda: ["json", "html"])
    charts: list[str] = Field(default_factory=list)


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "[%(asctime)s] %(levelname)-5s %(name)s — %(message)s"
    file: str | None = None


class BenchmarkInfoConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = "default"
    description: str = ""


# ---------------------------------------------------------------------------
# Top-level schema
# ---------------------------------------------------------------------------
class BenchmarkConfig(BaseModel):
    """Validated, fully-resolved benchmark configuration."""

    model_config = ConfigDict(extra="allow")

    benchmark: BenchmarkInfoConfig = Field(default_factory=BenchmarkInfoConfig)
    suites: list[SuiteConfig] = Field(default_factory=list)
    engines: list[EngineConfig] = Field(default_factory=list)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    # ------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "BenchmarkConfig":
        """Load + validate a YAML config, resolving ``base:`` inheritance."""
        merged = _load_yaml_with_base(Path(path))
        try:
            return cls.model_validate(merged)
        except Exception as exc:
            raise ConfigError(f"Invalid config {path}: {exc}") from exc

    # ------------------------------------------------------------------
    def enabled_suites(self) -> list[SuiteConfig]:
        return [s for s in self.suites if s.enabled]

    def enabled_engines(self) -> list[EngineConfig]:
        return [e for e in self.engines if e.enabled]

    def all_metric_names(self) -> list[str]:
        names = list(self.metrics.accuracy) + list(self.metrics.performance)
        # Robustness produces its own metrics on top of these, not separate keys.
        return names


# ---------------------------------------------------------------------------
def _load_yaml_with_base(path: Path) -> dict[str, Any]:
    """Load ``path`` and recursively merge any ``base:`` parent file."""
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top-level value must be a mapping")

    base = data.pop("base", None)
    if base:
        base_path = (path.parent / base).resolve() if not Path(base).is_absolute() else Path(base)
        # Fall back to walking up one level when configs ship inside a configs/ folder.
        if not base_path.exists():
            base_path = (path.parent.parent / base).resolve()
        if not base_path.exists():
            raise ConfigError(f"{path}: base config {base!r} not found")
        parent = _load_yaml_with_base(base_path)
        return _deep_merge(parent, data)
    return data


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``overlay`` into ``base``. List of dicts is merged by ``id``."""
    out = dict(base)
    for k, v in overlay.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        elif (
            k in out
            and isinstance(out[k], list)
            and isinstance(v, list)
            and out[k]
            and isinstance(out[k][0], dict)
            and "id" in out[k][0]
        ):
            out[k] = _merge_id_list(out[k], v)
        else:
            out[k] = v
    return out


def _merge_id_list(
    base_list: list[dict[str, Any]],
    overlay_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {item["id"]: dict(item) for item in base_list if isinstance(item, dict) and "id" in item}
    for item in overlay_list:
        if isinstance(item, dict) and "id" in item:
            if item["id"] in by_id:
                by_id[item["id"]] = _deep_merge(by_id[item["id"]], item)
            else:
                by_id[item["id"]] = dict(item)
    return list(by_id.values())
