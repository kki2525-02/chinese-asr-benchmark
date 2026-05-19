"""Custom engine example — add a new ASR service in ~10 lines.

Implementation steps:
1. Subclass `ASREngine`.
2. Set the `engine_id` class attribute.
3. Implement `transcribe(sample) -> str`.
4. Apply the `@register_engine` decorator.

After that, the engine is usable both via YAML configs (with
`engines: [{id: <your_id>}]`) and programmatically through
`EngineRegistry.create("your_id")`.

Run from the repo root::

    python examples/02_custom_engine.py
"""
from __future__ import annotations

import random

from asr_bench import ASREngine, EngineRegistry, register_engine
from asr_bench.engines.base import Sample


@register_engine
class CharShuffleEngine(ASREngine):
    """A toy 'engine' that returns the ground truth with random character swaps.

    Used here purely as a demonstration of how easy it is to plug in your
    own engine. In production you would call a real ASR service from
    `transcribe`.
    """

    engine_id = "char_shuffle"

    def __init__(self, swap_probability: float = 0.05, seed: int = 42, **params):
        super().__init__(swap_probability=swap_probability, seed=seed, **params)
        self.swap_probability = swap_probability
        self._rng = random.Random(seed)

    def transcribe(self, sample: Sample) -> str:
        # In a real engine you'd do something like:
        #   return my_client.recognize(sample.audio_path)
        chars = list(sample.ground_truth)
        for i in range(len(chars) - 1):
            if self._rng.random() < self.swap_probability:
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
        return "".join(chars)


def main() -> None:
    sample = Sample(
        sample_id="DEMO_001",
        audio_path="ignored.wav",      # type: ignore[arg-type]
        ground_truth="今天下午三点开会讨论项目进度。",
    )

    print("Available engines:", EngineRegistry.available())
    engine = EngineRegistry.create("char_shuffle", swap_probability=0.2)
    result = engine.run(sample)

    print(f"GT : {sample.ground_truth}")
    print(f"HYP: {result.hypothesis}")
    print(f"latency = {result.latency_sec * 1000:.1f}ms")


if __name__ == "__main__":
    main()
