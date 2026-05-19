"""Accuracy metrics for Chinese ASR.

Implemented:

* :func:`cer`                — Character Error Rate (Levenshtein / |ref|)
* :func:`wer_space`          — Word Error Rate using whitespace tokenisation
* :func:`wer_jieba`          — Word Error Rate using jieba segmentation
* :func:`mer`                — Mixed Error Rate (Chinese chars + English words)
* :func:`punctuation_accuracy` — How well punctuation is preserved
* :func:`digit_accuracy`     — Digit / number recognition accuracy
* :func:`entity_accuracy`    — Proper-noun / entity recognition accuracy

All functions return a float in ``[0.0, 1.0]`` (or ``[0.0, ∞)`` for error
rates when the hypothesis is much longer than reference). They never
raise on empty input — by convention CER of "" vs "" is 0.0, and CER of
"abc" vs "" is 1.0.

See ``docs/METRICS_GUIDE.md`` for the formal definitions.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

import jieba
import Levenshtein

from asr_bench.utils.text_normalizer import normalize_for_metrics

# Pre-compiled regexes -------------------------------------------------------
_PUNCT_RE = re.compile(r"[\u3000-\u303F\uFF00-\uFFEF,.!?;:'\"()\[\]{}—…\-]+")
_DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")
_CHINESE_DIGIT_MAP = str.maketrans(
    {
        "零": "0",
        "一": "1",
        "二": "2",
        "三": "3",
        "四": "4",
        "五": "5",
        "六": "6",
        "七": "7",
        "八": "8",
        "九": "9",
        "十": "10",
    }
)

# Silence jieba's initial dictionary log on import — important for CI noise.
jieba.setLogLevel("ERROR")


# ---------------------------------------------------------------------------
# Edit-distance based metrics
# ---------------------------------------------------------------------------
def _edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Token-level Levenshtein distance.

    ``python-Levenshtein`` operates on strings, so we encode each token
    as a single sentinel character. Works for vocabulary up to 65k —
    plenty for benchmark tokens.
    """
    vocab: dict[str, str] = {}

    def encode(tokens: Iterable[str]) -> str:
        out = []
        for t in tokens:
            if t not in vocab:
                vocab[t] = chr(0xE000 + len(vocab))  # Private Use Area
            out.append(vocab[t])
        return "".join(out)

    return Levenshtein.distance(encode(ref), encode(hyp))


def cer(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    case_sensitive: bool = False,
) -> float:
    """Character Error Rate.

    Formula::

        CER = (S + D + I) / N

    where S, D, I are substitutions / deletions / insertions of characters,
    and N is the number of characters in the reference.

    Args:
        reference:      Ground truth string.
        hypothesis:     Predicted string.
        normalize:      If True, apply :func:`normalize_for_metrics`
                        (full-width → half-width, strip whitespace, drop
                        punctuation, ...).
        case_sensitive: If False, lowercase both sides (English part).

    Returns:
        CER as a float. ``0.0`` if both inputs are empty after
        normalization. ``0.0`` if reference is empty and hypothesis is
        also empty; ``1.0`` if reference is empty but hypothesis isn't.
    """
    if normalize:
        reference = normalize_for_metrics(reference)
        hypothesis = normalize_for_metrics(hypothesis)
    if not case_sensitive:
        reference = reference.lower()
        hypothesis = hypothesis.lower()

    if not reference:
        return 0.0 if not hypothesis else 1.0

    distance = Levenshtein.distance(reference, hypothesis)
    return distance / len(reference)


def wer_space(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    case_sensitive: bool = False,
) -> float:
    """Word Error Rate using whitespace tokenisation.

    For Chinese text that has no whitespace, this collapses to CER.
    Useful when comparing engines that emit space-separated output
    (e.g. some streaming APIs that segment on pauses).
    """
    if normalize:
        reference = normalize_for_metrics(reference)
        hypothesis = normalize_for_metrics(hypothesis)
    if not case_sensitive:
        reference = reference.lower()
        hypothesis = hypothesis.lower()

    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()

    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0

    distance = _edit_distance(ref_tokens, hyp_tokens)
    return distance / len(ref_tokens)


def wer_jieba(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    case_sensitive: bool = False,
) -> float:
    """Word Error Rate using jieba Chinese segmentation.

    Closer to "true" WER for Chinese than character-level CER, because
    semantic units like "中英混合" are not unfairly punished for being
    multi-character.
    """
    if normalize:
        reference = normalize_for_metrics(reference)
        hypothesis = normalize_for_metrics(hypothesis)
    if not case_sensitive:
        reference = reference.lower()
        hypothesis = hypothesis.lower()

    ref_tokens = [t for t in jieba.lcut(reference) if t.strip()]
    hyp_tokens = [t for t in jieba.lcut(hypothesis) if t.strip()]

    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0

    distance = _edit_distance(ref_tokens, hyp_tokens)
    return distance / len(ref_tokens)


def mer(reference: str, hypothesis: str, *, normalize: bool = True) -> float:
    """Mixed Error Rate — character-level for Chinese, word-level for English.

    Tokenisation rule:

    * Run of CJK characters → emit each character as one token.
    * Run of ASCII alphabetic characters → emit the whole run as one token.
    * Digits → one token per digit (so ``2024`` = 4 tokens, fair to ``二零二四``).
    * Anything else (punctuation, whitespace) is dropped.

    This is the metric to use for code-switching benchmarks where neither
    pure CER (penalises English words by length) nor pure WER (penalises
    Chinese by lumping characters) is fair.
    """
    if normalize:
        reference = normalize_for_metrics(reference)
        hypothesis = normalize_for_metrics(hypothesis)

    ref_tokens = _mer_tokenize(reference)
    hyp_tokens = _mer_tokenize(hypothesis)

    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0

    distance = _edit_distance(ref_tokens, hyp_tokens)
    return distance / len(ref_tokens)


def _mer_tokenize(text: str) -> list[str]:
    """Implement the MER tokenisation rule described in :func:`mer`."""
    tokens: list[str] = []
    buf: list[str] = []
    mode = None  # "cjk" | "ascii" | None

    def flush() -> None:
        if not buf:
            return
        joined = "".join(buf)
        if mode == "ascii":
            tokens.append(joined.lower())
        elif mode == "cjk":
            tokens.extend(joined)         # one token per CJK char
        buf.clear()

    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            if mode != "cjk":
                flush()
                mode = "cjk"
            buf.append(ch)
        elif ch.isalpha() and ch.isascii():
            if mode != "ascii":
                flush()
                mode = "ascii"
            buf.append(ch)
        elif ch.isdigit():
            flush()
            mode = None
            tokens.append(ch)
        else:
            flush()
            mode = None
    flush()
    return tokens


# ---------------------------------------------------------------------------
# Structural sub-metrics
# ---------------------------------------------------------------------------
def punctuation_accuracy(reference: str, hypothesis: str) -> float:
    """Recall-style score for punctuation tokens in the reference.

    Returns the fraction of reference punctuation characters that appear
    (anywhere, with multiplicity) in the hypothesis. Returns ``1.0`` if
    the reference has no punctuation.
    """
    ref_puncts = _PUNCT_RE.findall(reference)
    if not ref_puncts:
        return 1.0
    ref_chars = "".join(ref_puncts)
    hyp_chars = "".join(_PUNCT_RE.findall(hypothesis))

    matched = 0
    remaining = list(hyp_chars)
    for ch in ref_chars:
        if ch in remaining:
            remaining.remove(ch)
            matched += 1
    return matched / len(ref_chars)


def digit_accuracy(reference: str, hypothesis: str) -> float:
    """Fraction of reference digit-runs correctly preserved in the hypothesis.

    Handles both Arabic ("2024") and Chinese-character digits ("二零二四")
    by normalising both sides to Arabic before comparison.
    """
    ref_runs = _extract_digit_runs(reference)
    if not ref_runs:
        return 1.0

    hyp_runs = _extract_digit_runs(hypothesis)
    hyp_multiset = list(hyp_runs)
    matched = 0
    for r in ref_runs:
        if r in hyp_multiset:
            hyp_multiset.remove(r)
            matched += 1
    return matched / len(ref_runs)


def _extract_digit_runs(text: str) -> list[str]:
    normalised = text.translate(_CHINESE_DIGIT_MAP)
    return _DIGIT_RE.findall(normalised)


def entity_accuracy(reference_entities: list[str], hypothesis: str) -> float:
    """Recall over a pre-tagged list of reference entities.

    Args:
        reference_entities: List of strings expected to appear in the hypothesis.
        hypothesis:         The engine output.

    Returns:
        Fraction of entities found (case-insensitive substring match).
        ``1.0`` if the entity list is empty.
    """
    if not reference_entities:
        return 1.0
    hyp_lower = hypothesis.lower()
    hits = sum(1 for e in reference_entities if e.lower() in hyp_lower)
    return hits / len(reference_entities)
