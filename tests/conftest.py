"""Shared pytest fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest

from asr_bench.engines.base import Sample

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def repo_root() -> Path:
    """Path to the repository root."""
    return REPO_ROOT


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def mock_responses_path() -> Path:
    return FIXTURES_DIR / "mock_responses.json"


@pytest.fixture
def basic_sample() -> Sample:
    """A small, well-behaved L1 sample for unit tests."""
    return Sample(
        sample_id="L1_TEST",
        audio_path=Path("/tmp/does_not_exist.wav"),
        ground_truth="明天下午三点开会。",
        scene="普通话",
        duration_sec=5.0,
        snr_db=30.0,
    )


@pytest.fixture(autouse=True)
def _clean_registry():
    """Snapshot the registry, restore after each test.

    Tests are free to register / unregister engines without polluting
    later tests.
    """
    from asr_bench.engines.registry import EngineRegistry

    snapshot = dict(EngineRegistry._registry)  # noqa: SLF001
    try:
        yield
    finally:
        EngineRegistry._registry = snapshot  # noqa: SLF001
