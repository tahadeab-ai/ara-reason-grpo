"""Unit tests for space/app.py UI parsing and RTL formatting without loading GGUF."""

from __future__ import annotations

import pytest

from space.app import (
    ARABIC_SYSTEM_PROMPT,
    EXAMPLES,
    build_qwen3_prompt,
    compute_arabic_purity_pct,
    format_rtl_answer_html,
    format_rtl_think_html,
    parse_reasoning_output,
)


def test_build_qwen3_prompt_uses_arabic_system_prompt() -> None:
    prompt = build_qwen3_prompt("كم ناتج 2 + 2؟")
    assert ARABIC_SYSTEM_PROMPT in prompt
    assert "<|im_start|>user\nكم ناتج 2 + 2؟<|im_end|>" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")


def test_parse_reasoning_output_pure_arabic_and_rtl_html() -> None:
    raw = (
        "<think>\nنضرب ٣ في ٤ لنحصل على ١٢ ريالاً.\n</think>\n"
        "<answer>12</answer>"
    )
    parsed = parse_reasoning_output(raw)
    assert parsed["think_text"] == "نضرب ٣ في ٤ لنحصل على ١٢ ريالاً."
    assert parsed["answer_text"] == "12"
    assert parsed["arabic_purity_pct"] == pytest.approx(100.0)

    think_html = format_rtl_think_html(parsed["think_text"])
    answer_html = format_rtl_answer_html(parsed["answer_text"])
    assert 'dir="rtl"' in think_html
    assert 'dir="rtl"' in answer_html
    assert "الإجابة النهائية: 12" in answer_html


def test_compute_arabic_purity_mixed_english() -> None:
    purity = compute_arabic_purity_pct("نحسب 5 + 5 equals 10")
    assert 0.0 < purity < 60.0


def test_examples_cover_western_and_eastern_digits() -> None:
    assert len(EXAMPLES) == 4
    joined = " ".join(ex[0] for ex in EXAMPLES)
    assert any(ch in joined for ch in "0123456789")
    assert any(ch in joined for ch in "٠١٢٣٤٥٦٧٨٩")
