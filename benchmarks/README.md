# Benchmark suites

The repo ships three layered test suites totalling **45 samples**. See
[`../docs/BENCHMARK_DESIGN.md`](../docs/BENCHMARK_DESIGN.md) for the
design rationale.

| Suite           | Samples | Purpose                                         |
|-----------------|--------:|-------------------------------------------------|
| `L1_basic`      | 15      | Standard Mandarin smoke test; used in CI.       |
| `L2_scenarios`  | 15      | 7 real-world scenes (code-switching, dialect, noise, fast speech, multi-speaker, jargon, baseline). |
| `L3_adversarial`| 15      | 5 adversarial patterns: homophones, brand names, code-switching, digit dense, colloquial fillers. |

Each suite directory contains:

* `manifest.csv` — one row per sample with metadata (scene, duration,
  SNR, speaker count, ...).
* `ground_truth.json` — one entry per `sample_id` with the reference
  transcription, optional entity list, and design notes (L3 only).

## Audio files

Real audio is **not** committed. The framework runs end-to-end against
mock engines that read pre-recorded hypothesis strings from
`tests/fixtures/mock_responses.json`, so no audio is needed for the
benchmark to be reproducible.

To use the real Whisper engine you must provide your own audio files at
the paths listed in `manifest.csv`. The framework supports WAV / MP3 /
OGG / FLAC via librosa.

## Scenarios in L2

| Scene       | Samples              | Notes                                  |
|-------------|----------------------|----------------------------------------|
| 普通话       | `L2_014`, `L2_015`   | Baseline warm-up samples.              |
| 中英混合     | `L2_001`–`L2_003`    | Code-switching test cases.             |
| 方言口音     | `L2_004`, `L2_005`   | Northern colloquial + Wu Chinese.      |
| 嘈杂环境     | `L2_006`, `L2_007`   | SNR 5–8 dB.                            |
| 快语速       | `L2_008`, `L2_009`   | ~1.5x normal speaking rate.            |
| 多人对话     | `L2_010`, `L2_011`   | 2 speakers, conversational turn-taking.|
| 专业术语     | `L2_012`, `L2_013`   | ML / NLP domain jargon.                |

## Adversarial patterns in L3

| Pattern        | Samples           | Why ASR fails here                                  |
|----------------|-------------------|-----------------------------------------------------|
| 同音字          | `L3_001`, `L3_002`| Tonal homophones (zài/zài, ná/nǎ).                  |
| 专有名词        | `L3_003`–`L3_005`,`L3_014` | Brand names not in LM dictionary.          |
| 代码切换        | `L3_006`–`L3_008`,`L3_015` | Inline English nouns / verbs.              |
| 数字组合        | `L3_009`–`L3_011`| Phone numbers, dates, percentages.                  |
| 口语化省略      | `L3_012`, `L3_013`| Fillers ("那个", "就是说") and partial repeats.      |

See [`../docs/BADCASE_ANALYSIS.md`](../docs/BADCASE_ANALYSIS.md) for a
sample-by-sample failure analysis.
