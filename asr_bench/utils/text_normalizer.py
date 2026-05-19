"""Chinese text normalisation for fair metric comparison.

Default ``normalize_for_metrics`` performs:

1. Full-width → half-width (NFKC normalisation).
2. Trim outer whitespace and collapse internal whitespace runs.
3. Drop punctuation (controlled by a flag).
4. Convert Chinese-character digits to Arabic when surrounded by digits
   (``二零二四`` → ``2024``). Standalone uses are left alone to avoid
   changing common words.
5. Lowercase ASCII letters.

The intent is that two strings differing only in trivial typographic
ways (full-width comma vs half-width comma, optional spaces, optional
punctuation) get the same CER. See ``docs/METRICS_GUIDE.md`` for the
rationale.
"""
from __future__ import annotations

import re
import unicodedata

_PUNCT_CHARS = (
    # CJK punctuation block
    "\u3000\u3001\u3002\u300a\u300b\u300c\u300d\u300e\u300f\u3010\u3011"
    # full-width forms
    "\uff01\uff02\uff03\uff05\uff06\uff07\uff08\uff09\uff0c\uff0e\uff1a"
    "\uff1b\uff1f\uff5e"
    # ASCII punctuation we treat as noise for ASR
    ",.!?;:\"'()[]{}—…-"
)
_PUNCT_RE = re.compile(f"[{re.escape(_PUNCT_CHARS)}]")
_SPACE_RE = re.compile(r"\s+")

_CHINESE_DIGITS = {
    "零": "0", "〇": "0",
    "一": "1", "壹": "1",
    "二": "2", "貳": "2", "贰": "2", "两": "2",
    "三": "3", "叁": "3",
    "四": "4", "肆": "4",
    "五": "5", "伍": "5",
    "六": "6", "陸": "6", "陆": "6",
    "七": "7", "柒": "7",
    "八": "8", "捌": "8",
    "九": "9", "玖": "9",
}

# A run of >= 2 Chinese-digit characters is reliably a number.
_CHINESE_DIGIT_RUN_RE = re.compile(
    "(" + "|".join(map(re.escape, _CHINESE_DIGITS.keys())) + "){2,}"
)


def normalize_for_metrics(
    text: str,
    *,
    strip_punct: bool = True,
    normalize_digits: bool = True,
    collapse_whitespace: bool = True,
    lowercase: bool = True,
) -> str:
    """Apply the standard normalisation pipeline.

    Args:
        text:                 Input string.
        strip_punct:          If True, drop punctuation characters.
        normalize_digits:     If True, convert runs of Chinese-character
                              digits to Arabic.
        collapse_whitespace:  Collapse internal whitespace to a single space.
        lowercase:            Lowercase ASCII characters.

    Returns:
        The normalised string.

    Example:
        >>> normalize_for_metrics("二零二四年, Hello!")
        '2024年 hello'
    """
    if not text:
        return ""

    # 1) Unicode normalisation (NFKC handles full-width → half-width)
    text = unicodedata.normalize("NFKC", text)

    # 2) Whitespace
    text = text.strip()
    if collapse_whitespace:
        text = _SPACE_RE.sub(" ", text)

    # 3) Digit-run normalisation
    if normalize_digits:
        text = _CHINESE_DIGIT_RUN_RE.sub(
            lambda m: "".join(_CHINESE_DIGITS[ch] for ch in m.group(0)),
            text,
        )

    # 4) Punctuation
    if strip_punct:
        text = _PUNCT_RE.sub("", text)

    if lowercase:
        text = text.lower()

    # Re-collapse: stripping punctuation can create double spaces.
    if collapse_whitespace:
        text = _SPACE_RE.sub(" ", text).strip()

    return text
