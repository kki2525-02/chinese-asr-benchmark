"""Unit tests for asr_bench.utils.text_normalizer."""
from __future__ import annotations

import pytest

from asr_bench.utils.text_normalizer import normalize_for_metrics


class TestNormalizer:
    def test_empty_string(self):
        assert normalize_for_metrics("") == ""

    def test_strip_outer_whitespace(self):
        assert normalize_for_metrics("  hello  ") == "hello"

    def test_collapse_internal_whitespace(self):
        assert normalize_for_metrics("a   b\tc") == "a b c"

    def test_full_width_to_half_width(self):
        # Full-width English / digits / punctuation collapsed.
        assert normalize_for_metrics("HELLO,123!") == "hello123"

    def test_strip_chinese_punctuation(self):
        assert normalize_for_metrics("明天,开会。") == "明天开会"

    def test_chinese_digit_run_normalisation(self):
        assert normalize_for_metrics("二零二四年") == "2024年"

    def test_single_chinese_digit_left_alone(self):
        # Standalone Chinese digit is ambiguous (could be a name) — preserved.
        assert normalize_for_metrics("一只猫") == "一只猫"

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("你好,世界!", "你好世界"),
            ("Hello World", "hello world"),
            ("二〇二四", "2024"),
            ("\u3000开会\u3000", "开会"),
        ],
    )
    def test_parametrized(self, raw, expected):
        assert normalize_for_metrics(raw) == expected

    def test_preserve_punctuation_flag(self):
        result = normalize_for_metrics("你好,世界。", strip_punct=False)
        assert "," in result or "," in result
        assert "。" in result or "." in result

    def test_disable_digit_normalisation(self):
        assert normalize_for_metrics("二零二四", normalize_digits=False) == "二零二四"

    def test_disable_lowercase(self):
        assert normalize_for_metrics("Hello", lowercase=False) == "Hello"
