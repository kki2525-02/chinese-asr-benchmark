"""Quickstart: run a smoke benchmark in 5 lines.

Reads the bundled YAML config, runs L1_basic against the two Mock engines,
and writes both a JSON result file and an HTML report.

Run from the repo root::

    python examples/01_quickstart.py
"""
from asr_bench import Evaluator

evaluator = Evaluator.from_yaml("configs/quick_smoke.yaml")
results = evaluator.run()
report_path = evaluator.save_report(results)

print(f"\nReport written to: {report_path}")
print(f"Top-line CER per engine:")
for engine, stats in results["summary"]["per_engine"].items():
    cer = stats.get("cer", {}).get("mean")
    if cer is not None:
        print(f"  {engine:15s}  CER = {cer * 100:.2f}%")
