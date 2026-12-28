"""Unit tests for M2 Dataset v2 verification filters, dedup, and M3 label masking."""

from __future__ import annotations

import pytest

from src.data.build_dataset_v2 import (
    classify_cot_bucket,
    clean_teacher_completion,
    deduplicate_examples,
    verify_teacher_trace,
)
from src.training.sft_v2 import mask_prompt_labels


def test_verify_teacher_trace_valid_arabic_math() -> None:
    comp = (
        "<think>\n"
        "لنفهم المسألة أولاً: لدينا 3 تفاحات ثم أضفنا 5 تفاحات.\n"
        "نحسب المجموع: 3 + 5 = 8 تفاحات.\n"
        "</think>\n"
        "<answer>8</answer>"
    )
    ok, reason = verify_teacher_trace(comp, "8")
    assert ok is True
    assert reason == "ok"


def test_verify_teacher_trace_rejects_wrong_answer() -> None:
    comp = (
        "<think>لنفهم المسألة: 3 + 5 = 9.</think><answer>9</answer>"
    )
    ok, reason = verify_teacher_trace(comp, "8")
    assert ok is False
    assert reason == "incorrect_answer"


def test_verify_teacher_trace_rejects_truncated() -> None:
    comp = "<think>لنفهم المسألة: 3 + 5 = 8"
    ok, reason = verify_teacher_trace(comp, "8")
    assert ok is False
    assert reason == "truncated_or_missing_tags"


def test_verify_teacher_trace_rejects_english_and_cjk() -> None:
    eng = "<think>لنفهم المسألة: therefore 3 + 5 = 8.</think><answer>8</answer>"
    ok, reason = verify_teacher_trace(eng, "8")
    assert ok is False
    assert reason == "english_prose_leakage"

    cjk = "<think>لنفهم المسألة: 你好 3 + 5 = 8.</think><answer>8</answer>"
    ok, reason = verify_teacher_trace(cjk, "8")
    assert ok is False
    assert reason == "cjk_leakage"


def test_verify_teacher_trace_rejects_missing_arithmetic() -> None:
    comp = "<think>لنفهم المسألة جيداً ونستنتج النتيجة مباشرة.</think><answer>8</answer>"
    ok, reason = verify_teacher_trace(comp, "8")
    assert ok is False
    assert reason == "missing_arithmetic_step"


def test_verify_teacher_trace_rejects_repetition_loop() -> None:
    loop = "نجمع العدد الأول والثاني " * 12
    comp = f"<think>{loop} 3 + 5 = 8.</think><answer>8</answer>"
    ok, reason = verify_teacher_trace(comp, "8")
    assert ok is False
    assert reason == "repetition_loop"


def test_deduplicate_examples_exact_and_near() -> None:
    rows = [
        {"problem_id": "a", "question": "مع أحمد خمس تفاحات واشترى ثلاث تفاحات إضافية كم معه؟"},
        {"problem_id": "b", "question": "مع أحمد خمس تفاحات واشترى ثلاث تفاحات إضافية كم معه؟"},
        {"problem_id": "c", "question": "مع أحمد خمس تفاحات واشترى ثلاث تفاحات إضافية كم معه!"},
        {"problem_id": "d", "question": "سافر قطار بسرعة ستين كيلومتراً في الساعة لمدة ثلاث ساعات."},
    ]
    kept, removed = deduplicate_examples(rows, jaccard_threshold=0.85)
    assert len(kept) == 2
    assert removed == 2


def test_classify_cot_bucket() -> None:
    assert classify_cot_bucket(40) == "short"
    assert classify_cot_bucket(100) == "medium"
    assert classify_cot_bucket(200) == "long"


def test_clean_teacher_completion_strips_english_scratchpad() -> None:
    raw = (
        "<think>\nOkay, let's solve 3 + 5 = 8.\n</think>\n"
        "لنفهم المسألة أولاً: نجمع 3 + 5 = 8.\n"
        "<answer>8</answer>"
    )
    cleaned = clean_teacher_completion(raw)
    assert cleaned.startswith("<think>\nلنفهم المسألة")
    assert "Okay" not in cleaned
    ok, reason = verify_teacher_trace(cleaned, "8")
    assert ok is True
    assert reason == "ok"


def test_mask_prompt_labels_assistant_only() -> None:
    input_ids = [10, 20, 30, 40, 50]
    labels = mask_prompt_labels(input_ids, prompt_len=3)
    assert labels == [-100, -100, -100, 40, 50]

    assert mask_prompt_labels(input_ids, prompt_len=5) == [-100, -100, -100, -100, -100]
    with pytest.raises(ValueError):
        mask_prompt_labels(input_ids, prompt_len=-1)
