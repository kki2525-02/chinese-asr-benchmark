# Design decisions — development log

This file is the place where non-obvious technical choices get
explained. The rule is simple: when a future contributor (or you, six
months later) wonders "why is it like this?", the answer should be
here. Each entry has the form *context → considered alternatives →
choice → consequences*.

---

## Decision 1 — ABC over `typing.Protocol`

**Context.** The engine layer needs a clear contract — what methods
must subclasses implement, what types do they accept, what do they
return.

**Considered alternatives.**

1. `typing.Protocol` — structural / duck typing.
   - Pros: zero-overhead, no inheritance forced, plays well with mypy.
   - Cons: doesn't enforce `__init__` shape; subclasses can silently
     skip methods and only fail at first call site; IDE autocomplete
     for subclass authors is weaker.
2. `abc.ABC` — explicit nominal subclassing.
   - Pros: subclasses *must* inherit and *must* implement abstract
     methods (TypeError at instantiation); explicit constructor
     shape; matches existing Python conventions (`Dataset`, `Sampler`
     in PyTorch).
   - Cons: forces inheritance; subtype is checked by `isinstance`
     which couples engines to the framework.

**Choice.** ABC.

**Why.** The first time I drafted this with `Protocol`, I forgot
to make `engine_id` a class attribute on a test double. Tests
passed (Protocol doesn't check class attributes). Then a YAML config
referenced `engine_id="my_engine"` and the registry quietly created
the wrong class. The error finally surfaced as `EngineNotFoundError`
30 seconds into a benchmark.

ABC moves that error from "30 seconds into a benchmark" to "at
import time", which is the kind of trade-off that matters when
benchmarks take 30 minutes.

**Consequence.** Engines must `from asr_bench.engines.base import
ASREngine` — a small import-time coupling. We mitigate by keeping
`base.py` dependency-free (no numpy, no librosa, no torch).

---

## Decision 2 — ThreadPoolExecutor over ProcessPoolExecutor

**Context.** The benchmark fans out N samples × M engines, and we want
to use multiple cores.

**Considered alternatives.**

1. `multiprocessing` / `ProcessPoolExecutor`.
   - Pros: true parallelism; no GIL issues; safe for engines that
     leak state.
   - Cons: every worker re-imports the whole package, including
     Whisper's 100 MB+ model load on every fork; pickling Sample
     objects with `Path` is OK but pickling engines is fraught
     (open HTTP clients, models on device, etc.); `start_method=fork`
     leaks file descriptors; `spawn` is slow.
2. `ThreadPoolExecutor`.
   - Pros: shared memory; engines are warmed up once and re-used;
     PyTorch / NumPy release the GIL for the heavy parts of inference.
   - Cons: pure-Python CPU work is bottlenecked by GIL; engines
     must be thread-safe.
3. `asyncio` + `aiohttp` for HTTP-based engines.
   - Pros: minimal overhead for I/O-bound mock engines.
   - Cons: doesn't help with local Whisper; mixing sync + async
     engines in one runner is a mess.

**Choice.** Thread pool.

**Why.** Profiling showed >85% of wall time was either (a) network
I/O for HTTP engines, or (b) inside PyTorch C++ for Whisper. Both
release the GIL. The remaining 15% — tokenisation, edit-distance —
parallelises poorly but is also so fast it doesn't matter at our
sample volumes (~45 samples). Threads also let `psutil` get a clean
RSS reading from a single PID, which `psutil.Process(pid=child)`
makes more painful in multiprocessing.

**Consequence.** Engines must avoid module-level mutable state.
The mock engines stash responses in instance attributes, which is
fine. Whisper's model object is built once per engine instance and
the underlying ops are thread-safe.

---

## Decision 3 — Pydantic over dataclass+manual validation

**Context.** YAML configs need to be validated before the engine
layer touches them. The schema has nested objects (suite list,
engine list, robustness sub-schema) and dotted overrides.

**Considered alternatives.**

1. `dataclasses` + manual `__post_init__` checks.
   - Pros: stdlib, no extra dep.
   - Cons: nested validation is tedious; no automatic JSON-schema
     generation; error messages are terse.
2. `pydantic` v1.
   - Pros: ubiquitous, well-known.
   - Cons: v1 is going EOL; v2 has different (better) defaults.
3. `pydantic` v2.
   - Pros: 5-10× faster validation than v1 (Rust core); excellent
     error messages; native support for `str | None` syntax.
   - Cons: requires Python 3.10+ for the modern union syntax.

**Choice.** Pydantic v2.

**Why.** Config error messages are the single biggest UX win in this
project. When a user writes `max_workers: -1`, the framework should
say:

```
Invalid config configs/full_benchmark.yaml: 1 validation error for BenchmarkConfig
runner.max_workers
  Input should be greater than or equal to 1 (type=value_error)
```

…not blow up halfway through the benchmark with `ValueError:
ThreadPoolExecutor max_workers must be greater than 0`.

**Consequence.** One extra runtime dependency. We pin
`pydantic>=2.5.0` so the migration story stays stable.

---

## Decision 4 — Inline base64 PNGs in HTML reports

**Context.** Charts need to land in the HTML report somehow.

**Considered alternatives.**

1. Separate PNG files next to the HTML.
   - Pros: small HTML; easy to inspect individual charts.
   - Cons: report is no longer a single file; users sharing reports
     via Slack/email tend to drop the asset directory.
2. SVG inline.
   - Pros: scalable, small for line charts.
   - Cons: matplotlib SVG output is bloated (raster gradients in
     heatmaps); rendering performance in browsers is poor for the
     larger charts.
3. Base64-encoded PNG inline.
   - Pros: single file, ships everywhere; matplotlib has it built in.
   - Cons: ~30% larger than the equivalent file; ugly when you `cat`
     the HTML.

**Choice.** Base64 PNG.

**Why.** "Single file" wins. Reports get attached to emails, dropped
into Slack DMs, shared with non-technical stakeholders. Asking them
to "make sure to also save the charts/ folder" is a non-starter.

**Consequence.** Reports are ~150 KB rather than ~80 KB. Acceptable.

---

## Decision 5 — Inline metric computation in the runner (not as a separate pass)

**Context.** Should the runner produce raw `(sample_id, hypothesis,
latency)` rows and let a second pass compute CER/WER, or compute
them inline?

**Considered alternatives.**

1. Two-pass: runner produces hypotheses, a separate `metrics` stage
   computes scores.
   - Pros: separation of concerns; easy to re-score with a new
     metric without re-running engines.
   - Cons: second pass needs to keep around the ground truth and
     scene metadata; partial failures (one engine fails on one
     sample) need careful row-alignment logic.
2. Inline: runner computes scores as part of building each row.
   - Pros: result rows are self-contained; checkpoint contains
     scores already (no separate metrics pass needed on resume);
     no row-alignment work.
   - Cons: re-scoring with a new metric requires re-running engines
     (expensive for Whisper).

**Choice.** Inline.

**Why.** Engines are the expensive part of the pipeline — we don't
want to re-score *or* re-run engines. The checkpoint stores both
the hypothesis (so future metric additions can be applied via
`asr-bench report --input <results.json>` without engines) **and**
the current metrics (so the report is rendered from the row alone).
Best of both worlds.

**Consequence.** Adding a new metric without re-running engines
requires using the saved hypothesis from `results/run_*.json` —
the `report` CLI command rebuilds from this. Tested in
`tests/test_mock_engines.py::TestEndToEnd::test_checkpoint_resume`.
