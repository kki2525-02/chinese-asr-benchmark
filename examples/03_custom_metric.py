"""Custom metric example — add a domain-specific accuracy metric.

Demonstrates two patterns:
1. Writing a stand-alone metric function with the same signature as the
   built-ins (ref, hyp) -> float.
2. Calling it manually on engine output without going through the runner.

For production use you'd add the metric name to the ACCURACY_FUNCS map
in `asr_bench.core.runner` so it can be triggered from YAML configs.

Run from the repo root::

    python examples/03_custom_metric.py
"""
from __future__ import annotations

import re

from asr_bench import EngineRegistry
from asr_bench.data.loader import load_suite

# Optional date pattern: yyyy-MM-dd / yyyy/MM/dd / yyyy年MM月dd日
_DATE_RE = re.compile(
    r"(\d{4})\s*[年\-./]\s*(\d{1,2})\s*[月\-./]\s*(\d{1,2})\s*日?"
)


def date_extraction_accuracy(reference: str, hypothesis: str) -> float:
    """Recall over dates extracted from the reference.

    Returns 1.0 when the reference contains no dates.
    """
    ref_dates = _DATE_RE.findall(reference)
    if not ref_dates:
        return 1.0
    hyp_dates = _DATE_RE.findall(hypothesis)
    hyp_set = {(y, m, d) for y, m, d in hyp_dates}
    hits = sum(1 for d in ref_dates if d in hyp_set)
    return hits / len(ref_dates)


def main() -> None:
    suite = load_suite("benchmarks/L1_basic")
    engine = EngineRegistry.create(
        "mock_baidu",
        response_file="tests/fixtures/mock_responses.json",
    )

    print(f"{'sample':<8} {'date_acc':>8}  GT")
    for sample in suite.samples:
        result = engine.run(sample)
        score = date_extraction_accuracy(sample.ground_truth, result.hypothesis)
        if _DATE_RE.search(sample.ground_truth):
            print(f"{sample.sample_id:<8} {score:>8.2f}  {sample.ground_truth[:30]}")


if __name__ == "__main__":
    main()
