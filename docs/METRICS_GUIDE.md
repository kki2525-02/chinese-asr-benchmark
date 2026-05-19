# Metrics — formal definitions

This document lists every metric `chinese-asr-benchmark` computes,
the formula behind it, the rationale, and known pitfalls.

> **Convention**: lower-is-better for error rates (`CER`, `WER`, `MER`),
> higher-is-better for accuracy rates (`punctuation_acc`, `digit_acc`,
> `entity_acc`), lower-is-better for performance (`RTF`, latency).

---

## 1. CER — Character Error Rate

\[
\text{CER} = \dfrac{S + D + I}{N}
\]

* \(S\) — substitutions (chars in ref replaced by something else in hyp)
* \(D\) — deletions (chars in ref missing from hyp)
* \(I\) — insertions (chars in hyp not present in ref)
* \(N\) — number of characters in the reference

Computed as Levenshtein distance on character sequences, divided by
reference length.

### Pitfalls
1. **CER can exceed 1.0** when the hypothesis is much longer than the
   reference (insertion-heavy). Our implementation does NOT clamp to
   `[0, 1]` because hiding this information makes degenerate engines
   look better than they are.
2. **Spaces and punctuation count** unless `normalize=True` (default).
3. **Empty-string corner case**: `cer("", "")` is defined as `0.0`
   (perfect), `cer("", "abc")` as `1.0` (everything is an insertion).

### Implementation
`asr_bench.metrics.accuracy.cer` — uses `python-Levenshtein` for the
core distance and our `text_normalizer.normalize_for_metrics` for the
default normalisation pass.

---

## 2. WER — Word Error Rate

\[
\text{WER} = \dfrac{S + D + I}{N_w}
\]

Same formula, but \(S/D/I/N_w\) count **word-level** edits.

We implement two variants:

* **`wer_space`** — split on whitespace. Useful when comparing engines
  that emit space-separated output. For pure Chinese this collapses
  to "1 word per utterance" and is essentially useless — use jieba.
* **`wer_jieba`** — uses `jieba.lcut` to segment Chinese into words.
  Closer to "true" WER for Chinese; compound terms like
  "自然语言处理" count as one or two tokens (depending on the dictionary)
  rather than 6 characters.

### Pitfalls
1. `wer_jieba` results depend on the jieba dictionary version. Pin
   `jieba>=0.42.1` in `requirements.txt` so different developers get
   the same numbers.
2. We strip whitespace tokens before counting; otherwise an extra
   newline would count as a deletion.

---

## 3. MER — Mixed Error Rate

For code-switching content. Tokenisation rule:

| Input run                       | Tokens emitted                     |
|---------------------------------|-------------------------------------|
| Chinese characters              | one token per character             |
| Run of ASCII alphabetic chars   | one token (the entire word, lower-cased) |
| Digits                          | one token per digit                 |
| Punctuation / whitespace        | dropped                             |

Then standard Levenshtein on the token sequence, normalised by reference
token count.

### Why MER?
Pure CER over-penalises English words: substituting "Python" with "Java"
costs 6 character edits even though it's logically a single mistake.
Pure WER under-penalises Chinese: an entire sentence becomes one or
two tokens. MER is the middle ground used in many published code-switching
ASR papers (e.g. Mandarin-English benchmarks from Datatang / AIShell).

---

## 4. Punctuation accuracy

\[
\text{PuncAcc} = \dfrac{\text{punctuation chars from ref found in hyp (with multiplicity)}}{\text{punctuation chars in ref}}
\]

Returns `1.0` when the reference has no punctuation.

### Why measure separately?
Many real-world ASR services apply punctuation as a **post-processing**
step (sometimes optional, sometimes via a separate model). Comparing
engines that emit punctuation against ones that don't would otherwise
unfairly punish the latter on CER.

---

## 5. Digit accuracy

Recall over digit *runs* in the reference, after normalising Chinese
digit characters (`二零二四`) to Arabic.

* Both reference and hypothesis are normalised before comparison, so
  the engine has freedom to emit either form.
* A "run" is a maximal sequence of digit characters, optionally
  containing a single decimal separator.

### Example

| Reference         | Hypothesis     | digit_acc |
|-------------------|----------------|----------:|
| `2024年`           | `2024年`        | 1.0       |
| `二零二四年`        | `2024年`        | 1.0       |
| `编号2024和3300`   | `编号2024`      | 0.5       |

---

## 6. Entity accuracy

Recall over a pre-tagged list of entities supplied by the benchmark
suite (case-insensitive substring match):

\[
\text{EntityAcc} = \dfrac{\#\{e \in \text{entities} : e \in \text{hyp}\}}{|\text{entities}|}
\]

* `1.0` when the entity list is empty.
* Match is **substring**, not exact — `"OpenAI"` matches anywhere in
  `"我们用openai写代码"` after lowercasing.

This is a coarse but useful metric for brand-name / proper-noun
sensitivity. Production deployments may want token-level NER instead.

---

## 7. RTF — Real-Time Factor

\[
\text{RTF} = \dfrac{T_\text{process}}{T_\text{audio}}
\]

* \(T_\text{process}\) — wall-clock seconds spent transcribing
* \(T_\text{audio}\) — duration of the source audio in seconds

| RTF | Meaning                          |
|-----|----------------------------------|
| 0.1 | 10× real time (very fast)        |
| 0.5 | 2× real time                     |
| 1.0 | Exactly real-time                |
| 2.0 | Half real-time (slow)            |

For streaming / live use, RTF > 0.7 is risky on commodity hardware
because spikes can push individual chunks past 1.0.

---

## 8. First-token latency

Seconds between sending audio and the first token in the hypothesis.

For non-streaming engines this equals the total `latency_sec`. For
streaming engines (Whisper streaming, real-time API), this is the
metric that most affects user perception ("did it hear me?").

---

## 9. Peak memory

RSS (resident set size) of the process, sampled at entry and exit
of the `PerformanceTracker` context. Reported in MB.

### Pitfalls
1. **Sampling resolution is coarse.** For very fast engines (mock
   responses in milliseconds), the reading might miss the actual peak.
2. **OS-dependent.** macOS reports physical resident memory; Linux
   reports VSZ-like RSS. Cross-platform comparisons are unsafe.

---

## 10. Robustness — degradation curves

Not a single number — a *curve* per (engine, axis):

* axis = SNR (dB) → CER goes up as SNR goes down
* axis = speed factor → CER goes up at 0.5x and 2.0x
* axis = sample rate → CER goes up at 8 kHz (phone-band)

`compute_degradation_curve(rows, axis_field, metric_field)` groups raw
rows and emits `(axis_value, mean, median, n)` tuples sorted by axis.
The HTML reporter then renders one line per engine.
