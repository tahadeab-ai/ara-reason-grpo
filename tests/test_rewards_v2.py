"""Adversarial unit tests for Reward System v2."""

from __future__ import annotations

import pytest

from src.rewards import (
    arabic_quality_v2,
    build_reward_funcs,
    compute_all_rewards,
    correctness_v2,
    format_v2,
    repetition_penalty_v2,
    truncation_penalty_v2,
    verified_steps_v2,
)


def test_pure_arabic_filler_wrong_answer_scores_low() -> None:
    filler = "<think>الحل صحيح لأن الحل صحيح</think><answer>999</answer>"
    correct = "<think>نحسب: 5 + 5 = 10</think><answer>10</answer>"

    filler_scores = compute_all_rewards(filler, "10", reward_version="v2")
    correct_scores = compute_all_rewards(correct, "10", reward_version="v2")

    assert filler_scores["verified_steps_v2"] == pytest.approx(0.0)
    assert filler_scores["correctness_v2"] == pytest.approx(0.0)
    assert filler_scores["total"] < 1.0
    assert correct_scores["total"] >= 3.0
    assert filler_scores["total"] < correct_scores["total"]


def test_math_variables_exempt_from_english_penalty() -> None:
    comp = "<think>نفرض أن x = 5 ثم 2x = 10 إذن 5 + 5 = 10</think><answer>10</answer>"
    assert arabic_quality_v2([comp])[0] == pytest.approx(0.60)
    assert verified_steps_v2([comp])[0] == pytest.approx(0.40)


def test_english_prose_penalty_and_cjk_zero() -> None:
    eng = "<think>الحل هو therefore نجمع 5 + 5 = 10</think><answer>10</answer>"
    # base = 0.60 * 1.0 (only Arabic letters counted? No, eng letters lower ratio too)
    # Penalty -0.30 per English prose word should strictly lower score below 0.60.
    assert arabic_quality_v2([eng])[0] < 0.30

    cjk = "<think>الحل هو 中文 5 + 5 = 10</think><answer>10</answer>"
    assert arabic_quality_v2([cjk])[0] == pytest.approx(0.0)


def test_truncated_output_triggers_penalty() -> None:
    truncated = "<think>نحسب 5 + 5 = 10</think><answer>10"
    assert truncation_penalty_v2([truncated])[0] == pytest.approx(-0.25)
    assert format_v2([truncated])[0] == pytest.approx(0.0)


def test_verified_steps_partial_for_operator_without_equals() -> None:
    partial = "<think>نحسب القيمة 5 + 5 ثم نكتب الناتج</think><answer>10</answer>"
    assert verified_steps_v2([partial])[0] == pytest.approx(0.15)


def test_repetition_penalty_v2_caps_at_minus_015() -> None:
    loop = "<think>" + " ".join(["الحل الصحيح هو دائما"] * 20) + "</think><answer>1</answer>"
    score = repetition_penalty_v2([loop])[0]
    assert score < 0.0
    assert score >= -0.15


def test_build_reward_funcs_v2_returns_six_callables() -> None:
    funcs = build_reward_funcs(reward_version="v2")
    names = [f.__name__ for f in funcs]
    assert names == [
        "correctness_v2",
        "arabic_quality_v2",
        "format_v2",
        "verified_steps_v2",
        "repetition_penalty_v2",
        "truncation_penalty_v2",
    ]
    assert correctness_v2(["<think>ح</think><answer>٤٢</answer>"], ["42"]) == [3.0]
