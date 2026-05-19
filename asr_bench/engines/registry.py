"""Engine registry — factory + lookup for :class:`ASREngine` subclasses.

The registry is a process-global singleton accessed via the
:class:`EngineRegistry` class methods. Engines register themselves with
the :func:`register_engine` decorator at import time::

    @register_engine
    class MockBaiduEngine(ASREngine):
        engine_id = "mock_baidu"
        ...

Lookups go through :meth:`EngineRegistry.create`, which returns a fresh
instance with the supplied params. The Whisper engine is loaded lazily
to avoid forcing every CI run to depend on ``openai-whisper``.
"""
from __future__ import annotations

from typing import Any

from asr_bench.engines.base import ASREngine
from asr_bench.errors import EngineNotFoundError
from asr_bench.utils.logger import get_logger

logger = get_logger(__name__)


class EngineRegistry:
    """Process-global registry of available ASR engines.

    Implemented with classmethods rather than module-level functions so
    callers can subclass for test isolation if ever needed.
    """

    _registry: dict[str, type[ASREngine]] = {}

    # ------------------------------------------------------------------
    @classmethod
    def register(cls, engine_cls: type[ASREngine]) -> type[ASREngine]:
        """Register an engine class. Returns the class unchanged."""
        engine_id = engine_cls.engine_id
        if not engine_id:
            raise ValueError(
                f"Cannot register {engine_cls.__name__}: empty `engine_id` class attribute."
            )
        if engine_id in cls._registry and cls._registry[engine_id] is not engine_cls:
            logger.warning(
                "Overwriting existing registration for engine_id=%r (was %s, now %s)",
                engine_id,
                cls._registry[engine_id].__name__,
                engine_cls.__name__,
            )
        cls._registry[engine_id] = engine_cls
        logger.debug("Registered engine %r → %s", engine_id, engine_cls.__name__)
        return engine_cls

    # ------------------------------------------------------------------
    @classmethod
    def create(cls, engine_id: str, **params: Any) -> ASREngine:
        """Instantiate an engine by id.

        Args:
            engine_id: The id used at registration time.
            **params: Forwarded to the engine constructor.

        Returns:
            A freshly-constructed :class:`ASREngine`. ``warmup()`` has
            NOT been called — the runner is responsible for that.

        Raises:
            EngineNotFoundError: If ``engine_id`` is unknown.
        """
        cls._maybe_lazy_load(engine_id)
        if engine_id not in cls._registry:
            raise EngineNotFoundError(
                f"No engine registered with id={engine_id!r}. "
                f"Available: {sorted(cls._registry.keys())}"
            )
        engine_cls = cls._registry[engine_id]
        return engine_cls(**params)

    # ------------------------------------------------------------------
    @classmethod
    def available(cls) -> list[str]:
        """Return all registered engine ids, sorted."""
        return sorted(cls._registry.keys())

    @classmethod
    def is_registered(cls, engine_id: str) -> bool:
        return engine_id in cls._registry

    @classmethod
    def unregister(cls, engine_id: str) -> None:
        """Remove an engine from the registry. Mostly for tests."""
        cls._registry.pop(engine_id, None)

    @classmethod
    def clear(cls) -> None:
        """Remove all registrations. Mostly for tests."""
        cls._registry.clear()

    # ------------------------------------------------------------------
    @classmethod
    def _maybe_lazy_load(cls, engine_id: str) -> None:
        """Import optional engines on demand.

        Whisper is heavy and optional, so we don't import it at package
        import time. The first time someone asks for ``whisper`` we try
        to import the module; if the dependency is missing the caller
        will see ``EngineNotFoundError`` rather than an ImportError at
        startup.
        """
        if engine_id == "whisper" and engine_id not in cls._registry:
            try:
                # Importing the module triggers @register_engine.
                from asr_bench.engines import whisper_engine  # noqa: F401
            except ImportError as exc:
                logger.warning("WhisperEngine unavailable: %s", exc)


def register_engine(cls: type[ASREngine]) -> type[ASREngine]:
    """Decorator form of :meth:`EngineRegistry.register`."""
    return EngineRegistry.register(cls)
