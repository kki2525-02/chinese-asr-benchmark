# Architecture

This document explains how `chinese-asr-benchmark` is structured and
why. It is the document you should read if you want to extend the
framework — add a new engine, add a metric, or change the report layout.

---

## Module map

```text
asr_bench/
├── cli.py            ← Click entrypoint (asr-bench run/report/diff)
├── core/
│   ├── config.py     ← pydantic YAML schema, `base:` inheritance
│   ├── evaluator.py  ← orchestrator: config → engines → suites → runner → report
│   ├── runner.py     ← ThreadPoolExecutor; computes metrics on the fly
│   └── checkpoint.py ← atomic JSON checkpoint for resumption
├── engines/
│   ├── base.py       ← ASREngine ABC + Sample / EngineResult dataclasses
│   ├── registry.py   ← @register_engine + EngineRegistry.create()
│   ├── mock_baidu.py / mock_aliyun.py / whisper_engine.py
│   └── ...
├── metrics/
│   ├── accuracy.py   ← CER, WER (jieba/space), MER, punct/digit/entity
│   ├── performance.py← RTF, latency, peak memory (psutil context manager)
│   ├── robustness.py ← degradation curve builder
│   └── aggregator.py ← group flat rows → per_engine / per_(engine, scene)
├── data/
│   ├── loader.py     ← BenchmarkSuite, manifest.csv + ground_truth.json
│   ├── augmenter.py  ← add_noise / change_speed / resample for L2/L3
│   └── splitter.py   ← split_by_level / split_by_scene helpers
├── reports/
│   ├── plotter.py    ← matplotlib → base64 PNG (6 chart types)
│   ├── html_reporter.py ← Jinja2 + custom filters
│   └── templates/report.html.j2
└── utils/
    ├── logger.py     ← setup_logging / get_logger (no global side effects)
    ├── audio.py      ← librosa / soundfile wrappers
    └── text_normalizer.py ← NFKC + Chinese-digit run conversion
```

---

## Runtime flow

```mermaid
flowchart TD
    CLI[asr-bench run] -->|YAML path| EvalFromYaml[Evaluator.from_yaml]
    EvalFromYaml --> Cfg[BenchmarkConfig\nvalidated by pydantic]
    Cfg --> BuildEngines[Build engines\nvia EngineRegistry]
    Cfg --> LoadSuites[Load suites\nload_suite&#40;path&#41;]
    BuildEngines --> Runner
    LoadSuites --> Runner
    Cfg --> CP[Checkpoint\n&#40;optional&#41;]
    CP --> Runner
    Runner -->|ThreadPool| EnginesPar[engine.run&#40;sample&#41;\nfor each &#40;s, e&#41; pair]
    EnginesPar -->|hypothesis| Metrics[Compute metrics\nCER / WER / RTF / ...]
    Metrics --> Rows[Flat list of rows]
    Rows --> Aggregate[aggregate_results&#40;&#41;]
    Aggregate --> Bundle[results dict]
    Bundle --> JSON[results/run_*.json]
    Bundle --> HTML[reports/run_*.html\n&#40;Jinja2 + base64 PNG&#41;]
```

---

## Key abstractions

### `ASREngine` (engines/base.py)

```python
class ASREngine(ABC):
    engine_id: str = ""              # MUST override

    def warmup(self): ...            # optional
    def close(self): ...             # optional
    def run(self, sample) -> EngineResult:
        # concrete: times + captures errors
    @abstractmethod
    def transcribe(self, sample) -> str: ...
```

* **Why ABC and not Protocol?** See
  [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md), decision #1.
* **Why a concrete `run` wrapping abstract `transcribe`?** The wrapper
  enforces uniform timing and error capture; subclasses can't get this
  wrong because they never see the timer.

### `EngineRegistry` (engines/registry.py)

Plain dict-of-class indexed by `engine_id`. The `@register_engine`
decorator inserts on import. `EngineRegistry.create("foo", **params)`
is the factory.

* **Lazy loading**: `whisper` is only imported when first requested.
  This keeps CI fast (no Whisper download) and stops `pip install`
  failures from blocking the whole framework.

### `BenchmarkConfig` (core/config.py)

Pydantic v2 schema with explicit sub-models for `suites`, `engines`,
`metrics`, `runner`, `output`, `logging`. The `base:` directive in
YAML enables shallow inheritance — `quick_smoke.yaml` overrides three
fields and inherits the rest from `default.yaml`.

### `ConcurrentRunner` (core/runner.py)

* `ThreadPoolExecutor` rather than `ProcessPoolExecutor` — the mock
  and HTTP engines are I/O-bound; Whisper releases the GIL inside
  PyTorch ops so threads still parallelise effectively.
* The runner computes metrics inline so the result rows are
  self-contained — no second pass needed before serialisation.
* `Checkpoint.mark_done` + `save_every=N` provides crash recovery
  without per-row I/O overhead.

### Result schema (rendered to JSON + HTML)

```jsonc
{
  "benchmark_name": "quick_smoke",
  "generated_at":   "2025-04-12T14:23:01Z",
  "engines":        ["mock_baidu", "mock_aliyun"],
  "suites":         ["L1_basic"],
  "metric_names":   ["cer", "wer_jieba", "rtf"],

  "rows": [
    {"sample_id": "L1_001", "engine_id": "mock_baidu",
     "suite_id": "L1_basic", "scene": "普通话",
     "cer": 0.018, "wer_jieba": 0.030, "rtf": 0.05,
     "latency_sec": 0.06, "hypothesis": "...", "ground_truth": "..."},
    ...
  ],

  "samples": [          // pivoted view (per-sample, per-engine columns)
    {"sample_id": "L1_001", "scene": "普通话",
     "ground_truth": "...",
     "engines": {
        "mock_baidu":  {"cer": 0.018, "hypothesis": "...", ...},
        "mock_aliyun": {"cer": 0.022, "hypothesis": "...", ...}
     }},
    ...
  ],

  "summary": {
    "per_engine":       { "mock_baidu":  {"cer": {"mean": 0.033, "stdev": 0.02, "n": 15}, ...}, ... },
    "per_engine_scene": { "mock_baidu::普通话": {...}, "mock_aliyun::方言口音": {...}, ... },
    "per_engine_suite": { "mock_baidu::L1_basic": {...}, ... },
    "n_samples": 15
  }
}
```

---

## Extension points

| You want to...               | Where to look                                       |
|------------------------------|-----------------------------------------------------|
| Add a new ASR service        | Subclass `ASREngine`, `@register_engine`. See `engines/mock_baidu.py` |
| Add a new accuracy metric    | Add function to `metrics/accuracy.py`; register in `_ACCURACY_FUNCS` in `runner.py` |
| Change report layout         | Edit `reports/templates/report.html.j2`             |
| Change chart styling         | Edit `reports/plotter.py`                           |
| Add a new audio perturbation | Add a method on `AudioAugmenter` in `data/augmenter.py` |
| Add a new suite              | Drop manifest.csv + ground_truth.json under `benchmarks/` |
| Change config schema         | Edit pydantic models in `core/config.py`            |
