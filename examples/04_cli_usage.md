# CLI usage guide

After `pip install -e .`, the `asr-bench` command is available globally
in the active environment.

## Commands

```bash
asr-bench --help
asr-bench run --help
asr-bench report --help
asr-bench diff --help
```

## 1. `asr-bench run` — execute a benchmark

```bash
# Smoke test — mock engines only, L1 suite, < 10 seconds
asr-bench run --config configs/quick_smoke.yaml

# Full benchmark — all suites, all engines (Whisper is slow, expect 30-60 min)
asr-bench run --config configs/full_benchmark.yaml

# Override the output directory
asr-bench run -c configs/quick_smoke.yaml -o results/smoke_2025-04-12/

# Disable checkpoint resumption (start fresh)
asr-bench run -c configs/full_benchmark.yaml --no-resume

# DEBUG-level logging
asr-bench run -c configs/quick_smoke.yaml --verbose
```

## 2. `asr-bench report` — regenerate HTML from a saved run

Useful when you tweak the report template and want to re-render without
re-running the engines:

```bash
asr-bench report --input results/latest.json
asr-bench report --input results/run_20250412_142301.json --output reports/refreshed.html
```

## 3. `asr-bench diff` — compare two engines' per-sample CER

Quickly find the samples where two engines diverge the most:

```bash
asr-bench diff --input results/latest.json \
               --baseline whisper \
               --target mock_baidu \
               --top 15
```

Sample output:

```text
Top 15 divergences (whisper → mock_baidu):

sample_id    Δ CER     base → target   ground_truth
--------------------------------------------------------------------------------
L3_003     -23.50%   28.30% →  4.80%   我们整个团队都在用飞书做项目协作和文档...
L3_014     -18.20%   25.40% →  7.20%   字节跳动旗下的火山引擎和阿里云在云服务市场...
L2_005     -17.80%   28.30% → 10.50%   侬今朝勒拉啥地方吃饭啊我请侬吃顿好的
...
```

## 4. Exit codes

| Code | Meaning                                        |
|-----:|------------------------------------------------|
| 0    | Success                                        |
| 1    | Unexpected fatal error (look for stack trace)  |
| 2    | Library-level error (`ASRBenchError` subclass) |

CI pipelines should fail the build on non-zero exit.

## 5. Output layout

After `asr-bench run`:

```text
results/
├── latest.json                  ← stable pointer, last run
├── run_20250412_142301.json     ← per-run snapshot
└── ...
reports/
├── run_20250412_142301.html     ← single-page HTML, self-contained
└── ...
checkpoints/
└── full_benchmark.json          ← resumable state (only when enabled)
```
