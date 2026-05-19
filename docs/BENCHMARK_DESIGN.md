# Benchmark suite design

The repo ships three layered suites. Each is hand-curated, not
auto-generated — the point is to expose specific failure modes, not
to maximise sample count.

| Suite           | Samples | Purpose                                        |
|-----------------|--------:|------------------------------------------------|
| `L1_basic`      | 15      | Standard Mandarin smoke test                   |
| `L2_scenarios`  | 15      | 7 real-world scenes                            |
| `L3_adversarial`| 15      | 5 adversarial patterns                         |

---

## L1 — Basic smoke test

15 standard-Mandarin sentences, 5–14 seconds each, no noise, single
speaker, with punctuation. Every commercial Chinese ASR should clear
CER < 5% here; if it doesn't, something is broken in the integration
itself (wrong sample rate, wrong language code, missing punctuation
toggle, etc.).

L1 is what runs in CI. If a refactor regresses L1 CER, you have a
real bug, not a noisy result.

---

## L2 — Scenario coverage

15 samples spread across 7 realistic scenarios:

| Scene       | Samples | What we're stress-testing                              |
|-------------|---------|--------------------------------------------------------|
| 普通话       | 2       | Sanity baseline alongside L2 conditions                |
| 中英混合     | 3       | Code-switching (Python, OpenAI, Kubernetes, MVP/Q3)    |
| 方言口音     | 2       | Northern colloquial ("咋安排啊") + Wu ("侬今朝...")     |
| 嘈杂环境     | 2       | Low SNR (5–8 dB), e.g. customer-support call recording |
| 快语速       | 2       | ~1.5× normal speaking rate                             |
| 多人对话     | 2       | 2-speaker turn-taking, conversational                  |
| 专业术语     | 2       | ML / NLP jargon (Transformer, N-gram, 支持向量机)       |

Reasonable engines should differ substantially across scenes — that's
the **point**. A flat CER across scenarios usually means the test set
is too easy, not that the engine is uniformly good.

### Why only 2–3 samples per scene?

Two reasons:

1. **Per-scene confidence intervals on n=2 are wide.** That's fine —
   L2 is not a regression gate, it's an **exploration tool**. If
   numbers diverge wildly between scenes, that's an interesting
   discussion point with stakeholders, not an alarm.
2. **Hand-curation scales linearly with sample count.** 15 hand-crafted
   sentences with intentional design rationale > 1500 auto-generated
   samples that all hit the same failure mode.

---

## L3 — Adversarial set

15 samples that target *known* ASR weaknesses. Every sample has a
`notes` field in `ground_truth.json` explaining why it should be hard.

| Pattern        | Samples                | Why ASR fails here                              |
|----------------|------------------------|-------------------------------------------------|
| 同音字          | L3_001, L3_002         | Tonal homophones ("在线" vs "再三")              |
| 专有名词        | L3_003–L3_005, L3_014  | Brand names absent from LM dictionary           |
| 代码切换        | L3_006–L3_008, L3_015  | Dense English nouns / verbs                     |
| 数字组合        | L3_009–L3_011          | Phone numbers, dates, percentages               |
| 口语化省略      | L3_012, L3_013         | Fillers and partial repeats                     |

L3 is **diagnostic**, not a pass/fail gate. CER on L3 is expected to
be 30%+ across the board — the interesting question is *what kind* of
errors each engine makes, not which is "best".

See [`BADCASE_ANALYSIS.md`](BADCASE_ANALYSIS.md) for sample-by-sample
failure analysis.

---

## Why this design and not a larger published corpus?

We considered AISHELL-1, AISHELL-2, WenetSpeech, and Common Voice 中文.
We chose hand-curation for three reasons:

1. **Reproducibility without licence headaches.** The published corpora
   have varying licences that make redistribution tricky. Our 45-line
   ground truth is MIT-licensed and embeds in the repo.
2. **Coverage > size for the failure-mode question.** Published corpora
   are designed for *training*, where size matters. Benchmarking is the
   opposite — a 45-sample suite that hits 5 known failure patterns
   beats a 500-hour corpus where 99% of samples are "easy".
3. **Audit-able by reviewers.** A 15-row CSV can be eyeballed in 30
   seconds. The "Where did this number come from?" question becomes
   trivially answerable.

In production we'd combine both: this layered suite for daily CI,
and a private/audited corpus for quarterly model selection.

---

## Adding new samples

Each sample needs:

1. A row in the suite's `manifest.csv` (sample_id, audio_path, scene,
   duration_sec, snr_db, speaker_count, has_punctuation, ...).
2. An entry in `ground_truth.json` (`text`, optional `entities`,
   optional `notes`).
3. Optionally, a hand-crafted `whisper_result` / `baidu_result` /
   `aliyun_result` entry in `tests/fixtures/mock_responses.json` so
   Mock engines have something to return. If absent, the Mock falls
   back to noisy-ground-truth.

Naming convention: `{Lx}_{NNN}`, e.g. `L2_016`.
