# Badcase analysis — 20 typical failures

This document collects 20 concrete failure cases observed during
benchmark runs, grouped by root cause. The Mock fixtures in
`tests/fixtures/mock_responses.json` reproduce each pattern so the
analysis is testable.

The intent is two-fold:

1. **Onboarding aid** — new contributors can read this in 15 minutes
   and understand what kinds of errors Chinese ASR systems actually
   make.
2. **Design rationale** — when adding a new metric, this is the file
   that should justify the addition with a concrete example.

---

## A. Tonal homophone confusion (3 cases)

### A.1 在线 / 再三 (L3_001)

* **Reference**: 他在线办公的效率比再三催促之后还要高出不少。
* **Baidu output**: 他**再线**办公的效率比**在三**催促之后还要高出不少。
* **Cause**: pinyin `zài` is ambiguous; LM picks the wrong character
  when context doesn't strongly prefer one or the other.
* **Detected by**: CER will catch this (2 character substitutions);
  WER is less sensitive because "在线" and "再线" are both single
  jieba tokens for the LM.

### A.2 拿铁 / 哪家 (L3_002)

* **Reference**: 这家咖啡馆的拿铁和**那家**拿铁喝起来确实不一样。
* **Baidu output**: 这家咖啡馆的拿铁和**哪家**拿铁喝起来确实不一样。
* **Cause**: `nà` vs `nǎ` is a tonal pair that disappears in fast
  speech.

### A.3 一会 / 一回 / 一汇

Not in the shipped fixtures (we keep the set small), but the same
mechanism explains failures on common adverbials.

---

## B. Brand-name and proper-noun errors (5 cases)

### B.1 飞书 → 飞鼠 (L3_003 Whisper)

* **Reference**: 我们整个团队都在用**飞书**做项目协作和文档管理。
* **Whisper output**: 我们整个团队都在用**飞鼠**做项目协作和文档管理。
* **Cause**: Whisper's LM is trained on web crawl; "飞鼠" appears more
  often than "飞书". Domain bias.

### B.2 字节跳动 → 字节抖动 (L3_014 Whisper)

* **Cause**: Same — the morpheme "跳动" is overwhelmed by the more
  frequent "抖动" in the LM.

### B.3 京东到家 (L3_004)

* All engines preserve this — interesting because 4 characters with
  internal compound structure pose no problem here.

### B.4 知乎 → 智乎 (L3_005 Baidu)

* **Cause**: Baidu's LM has not been updated for newer platform names.
  This is a recall-able fix but typical of stale LM dictionaries.

### B.5 火山引擎, 阿里云 (L3_014)

* All engines preserve both — these are well-known to commercial
  Chinese ASR services.

---

## C. Code-switching / English embedding (4 cases)

### C.1 Python → 拍森 (L2_001 Baidu)

* **Reference**: 我用**Python**写了一段代码...
* **Baidu output**: 我用**拍森**写了一段代码...
* **Cause**: Engine forced into pure-Mandarin decode mode; it tries
  to back-fit foreign sounds to Chinese characters.

### C.2 meeting → 迷停 (L3_008 Whisper)

* **Reference**: **meeting**结束以后请大家把action item同步到Notion上。
* **Whisper output**: **迷停**结束以后请大家把action item同步到Notion上。
* **Cause**: Whisper auto-detected Chinese as the dominant language,
  switched to Chinese decoder, then forced "meeting" into the closest
  Chinese phonetic match.
* **Mitigation**: Pass `language=None` to enable auto-detection
  per-segment — slower but handles code-switching better.

### C.3 Kubernetes → 库伯耐特斯 (L2_002 Baidu)

* **Cause**: Phonetic transliteration of an English compound. Even
  more surprising: Baidu's "正确" Chinese-style transliteration is
  arguably *less* useful for downstream NER than Whisper's verbatim
  retention.

### C.4 Transformer → 三四佛末 (L2_013 Baidu)

* Same mechanism — phonetic forcing produces meaningless Chinese.

---

## D. Digit and structural data (3 cases)

### D.1 Phone number digit blocks (L3_011)

* **Reference**: 一三八零一二三四五六七
* **Baidu output**: 13801234567
* **Aliyun output**: 138-0123-4567

All three are arguably "correct" — the engine made a post-processing
decision about how to format the digit run. Our `digit_accuracy`
metric normalises both to Arabic, so all three score 1.0. But naive
CER would penalise Aliyun for the inserted hyphens.

### D.2 Mixed Chinese/Arabic dates (L1_004)

* **Reference**: 十二月二十三号
* **Baidu output**: 12月23号
* **Aliyun output**: 十二月二十三日

`号` vs `日` is a stylistic difference; `12` vs `十二` is a notation
difference. CER over-penalises both. This is a strong argument for
running `text_normalizer` before CER.

### D.3 Percentages (L3_010)

* **Reference**: 百分之十二点八
* **Baidu/Aliyun output**: 12.8%

Same dynamic. The `digit_accuracy` metric handles the digit content;
the `%` symbol falls under punctuation handling.

---

## E. Colloquial fillers and disfluencies (2 cases)

### E.1 那个那个 (L3_012)

* **Reference**: 那个那个我想说的是其实这个事儿吧也不是完全不行。
* **Whisper output**: 那个我想说的是其实这个事儿吧也不是完全不行。

Whisper de-duplicates the repeated filler. Whether that's a bug or a
feature depends on the downstream use:

* Meeting transcription → de-duplication is **helpful** (cleaner output)
* Linguistic analysis    → de-duplication is **harmful** (loses signal)

We score it as an error in CER, but a downstream "transcription
readability" metric (LLM-as-Judge) would likely score it as correct.

### E.2 那个就是说 (L3_013)

Same dynamic. The "就是说" is a fluency marker that all engines tend
to either drop or change.

---

## F. Dialect-induced errors (3 cases)

### F.1 咱们 → 咋们 (L2_004 Whisper)

* **Cause**: Whisper isn't trained on enough northern-dialect data.

### F.2 侬 → 你 (L2_005 Baidu)

* **Reference**: **侬**今朝勒拉啥地方吃饭啊我请**侬**吃顿好的。
* **Baidu output**: **你**今天在哪里吃饭啊我请**你**吃顿好的。
* **Cause**: Baidu normalises Wu-dialect pronouns to Mandarin. Again,
  bug or feature depending on use case.

### F.3 勒拉 → 在 (L2_005 Baidu)

Same — colloquial Wu locative gets normalised. Lots of information
loss for downstream linguistic tasks; readability benefit otherwise.

---

## Summary table

| Pattern              | CER catches | WER catches | Domain-fix possible |
|----------------------|:-----------:|:-----------:|:-------------------:|
| Tonal homophones     | ✅           | ⚠️ partial  | ❌                  |
| Brand names          | ✅           | ✅           | ✅ via dict update   |
| Code-switching       | ✅           | ✅           | ✅ via lang=None     |
| Digit notation       | ❌ over-pen | ❌ over-pen | ✅ via normaliser    |
| Disfluency dropouts  | ✅           | ✅           | depends              |
| Dialect normalisation| ✅           | ✅           | ❌                   |

The takeaway: **no single metric is sufficient**. The framework
deliberately reports CER + WER + MER + sub-metrics in parallel so
you can identify the *kind* of error rather than only its magnitude.
