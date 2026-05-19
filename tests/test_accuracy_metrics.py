"""Unit tests for asr_bench.metrics.accuracy.

Coverage targets:

* Boundary cases (empty, identical, completely different)
* CER / WER on both Chinese-only and mixed text
* Punctuation handling
* Digit normalisation
* Case-sensitivity flags
* Substitution / deletion / insertion accounting
"""
from __future__ import annotations

import pytest

from asr_bench.metrics.accuracy import (
    cer,
    digit_accuracy,
    entity_accuracy,
    mer,
    punctuation_accuracy,
    wer_jieba,
    wer_space,
)


# ---------------------------------------------------------------------------
# CER
# ---------------------------------------------------------------------------
class TestCER:
    def test_empty_both(self):
        assert cer("", "") == 0.0

    def test_empty_reference_with_hypothesis(self):
        assert cer("", "abc") == 1.0

    def test_empty_hypothesis_with_reference(self):
        assert cer("abc", "") == 1.0

    def test_identical_strings(self):
        assert cer("明天开会", "明天开会") == 0.0

    @pytest.mark.parametrize(
        "ref,hyp,expected",
        [
            ("明天开会", "明天开车", 0.25),   # 1 substitution out of 4
            ("明天开会", "明天",      0.50),   # 2 deletions out of 4
            ("明天",     "明天开会",  1.00),   # 2 insertions; |ref|=2
        ],
    )
    def test_substitution_deletion_insertion(self, ref, hyp, expected):
        assert cer(ref, hyp, normalize=False) == pytest.approx(expected)

    def test_normalization_drops_punctuation(self):
        assert cer("明天,开会。", "明天开会") == pytest.approx(0.0)

    def test_normalization_handles_full_width(self):
        # Full-width comma and exclamation should be normalised away.
        assert cer("明天,开会!", "明天开会") == pytest.approx(0.0)

    def test_case_insensitive_english(self):
        assert cer("Hello World", "hello world", normalize=False) == pytest.approx(0.0)

    def test_case_sensitive_english(self):
        assert cer("Hello World", "hello world",
                   normalize=False, case_sensitive=True) > 0.0


# ---------------------------------------------------------------------------
# WER (space-tokenised)
# ---------------------------------------------------------------------------
class TestWERSpace:
    def test_identical(self):
        assert wer_space("hello world", "hello world") == 0.0

    def test_one_substitution(self):
        # 2 reference tokens, 1 substituted → 50%
        assert wer_space("hello world", "hello earth") == pytest.approx(0.5)

    def test_empty_reference(self):
        assert wer_space("", "") == 0.0
        assert wer_space("", "anything") == 1.0


# ---------------------------------------------------------------------------
# WER (jieba)
# ---------------------------------------------------------------------------
class TestWERJieba:
    def test_identical(self):
        assert wer_jieba("我爱中文自然语言处理", "我爱中文自然语言处理") == 0.0

    def test_compound_word_substitution(self):
        # jieba should treat "自然语言处理" as one or a few tokens — the
        # exact value depends on dictionary but it should be strictly < CER.
        ref = "我爱自然语言处理"
        hyp = "我爱机器学习处理"
        c = cer(ref, hyp)
        w = wer_jieba(ref, hyp)
        assert 0.0 < w <= 1.0
        # Substitution of a compound term should not be MORE penalised than CER.
        assert w <= c + 1e-9


# ---------------------------------------------------------------------------
# MER
# ---------------------------------------------------------------------------
class TestMER:
    def test_pure_chinese_matches_cer(self):
        ref = "我爱编程"
        hyp = "我爱测试"
        # MER and CER should give the same value when input is pure Chinese
        # (one token per CJK char) and contains no digits.
        assert mer(ref, hyp) == pytest.approx(cer(ref, hyp))

    def test_english_word_treated_as_single_token(self):
        # Single English word substitution is 1 token error, not N character
        # errors. CER would over-penalise here.
        ref = "用python写代码"
        hyp = "用java写代码"
        m = mer(ref, hyp)
        c = cer(ref, hyp)
        assert m < c    # MER should be more lenient

    def test_empty(self):
        assert mer("", "") == 0.0
        assert mer("", "abc") == 1.0


# ---------------------------------------------------------------------------
# Punctuation accuracy
# ---------------------------------------------------------------------------
class TestPunctuationAccuracy:
    def test_no_punctuation_in_ref(self):
        assert punctuation_accuracy("没有标点", "也没有") == 1.0

    def test_all_punctuation_preserved(self):
        assert punctuation_accuracy("你好,世界!", "你好,世界!") == 1.0

    def test_partial(self):
        # Reference has 2 punctuation marks; hypothesis has only 1 → 0.5
        assert punctuation_accuracy("你好,世界!", "你好,世界") == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Digit accuracy
# ---------------------------------------------------------------------------
class TestDigitAccuracy:
    def test_no_digits(self):
        assert digit_accuracy("没有数字", "也没有") == 1.0

    def test_arabic_match(self):
        assert digit_accuracy("会议在2024年", "会议在2024年") == 1.0

    def test_chinese_to_arabic_normalised(self):
        # Both reference and hypothesis are normalised before comparing,
        # so this should be a perfect match.
        assert digit_accuracy("二零二四年", "2024年") == 1.0

    def test_partial(self):
        assert digit_accuracy(
            "合同编号2024和3300",
            "合同编号2024",
        ) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Entity accuracy
# ---------------------------------------------------------------------------
class TestEntityAccuracy:
    def test_empty_entity_list(self):
        assert entity_accuracy([], "anything") == 1.0

    def test_all_present(self):
        assert entity_accuracy(["北京", "上海"], "我从北京飞到上海") == 1.0

    def test_partial(self):
        assert entity_accuracy(
            ["北京", "上海", "广州"],
            "我从北京飞到上海"
        ) == pytest.approx(2 / 3)

    def test_case_insensitive(self):
        assert entity_accuracy(["OpenAI"], "用 openai 写代码") == 1.0
