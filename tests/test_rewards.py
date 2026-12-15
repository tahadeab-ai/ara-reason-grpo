"""Unit tests for deterministic Arabic GRPO reward functions."""

from __future__ import annotations

import pytest

from src.rewards import (
    arabic_consistency_reward,
    compute_all_rewards,
    correctness_reward,
    extract_final_number,
    extract_tags,
    format_reward,
    normalize_arabic_digits,
    numeric_format_reward,
    repetition_penalty_reward,
)


def test_normalize_arabic_digits_and_separators() -> None:
    assert normalize_arabic_digits("١٢٣٫٥") == "123.5"
    assert normalize_arabic_digits("۰۱۲۳۴۵۶۷۸۹") == "0123456789"
    assert normalize_arabic_digits("1,234,567.89") == "1234567.89"
    assert normalize_arabic_digits("١٬٢٣٤٫٥٠") == "1234.50"
    # Comma outside numbers should remain untouched
    assert normalize_arabic_digits("أولاً, 15 + 25 = 40") == "أولاً, 15 + 25 = 40"


def test_extract_final_number_variants() -> None:
    assert extract_final_number("42") == pytest.approx(42.0)
    assert extract_final_number("الإجابة هي -12.5") == pytest.approx(-12.5)
    assert extract_final_number("٣/٤") == pytest.approx(0.75)
    assert extract_final_number("1,250") == pytest.approx(1250.0)
    assert extract_final_number("5/0") is None
    assert extract_final_number("لا يوجد رقم") is None


def test_valid_arabic_reasoning_western_digits_exact_match() -> None:
    completion = (
        "<think>نحسب مجموع التفاحات لدى أحمد وسارة: نجمع العدد الأول 15 مع العدد الثاني 25 "
        "فنحصل على الناتج النهائي 40 تفاحة.</think>\n"
        "<answer>40</answer>"
    )
    rewards = compute_all_rewards(completion, "40")
    assert rewards["format"] == pytest.approx(0.5)
    assert rewards["arabic_consistency"] == pytest.approx(0.4)
    assert rewards["numeric_format"] == pytest.approx(0.4)
    assert rewards["correctness"] == pytest.approx(2.0)
    assert rewards["repetition_penalty"] == pytest.approx(0.0)
    assert rewards["total"] == pytest.approx(3.3)


def test_valid_arabic_reasoning_eastern_digits_and_fraction_match() -> None:
    completion_decimal = (
        "<think>نقسم المبلغ الكلي بالتساوي بين شخصين كما هو مطلوب في المسألة الحسابية "
        "للوصول إلى النصيب الصحيح لكل فرد.</think>\n"
        "<answer>١٢٣٫٥</answer>"
    )
    rewards_dec = compute_all_rewards(completion_decimal, "123.5")
    assert rewards_dec["format"] == pytest.approx(0.5)
    assert rewards_dec["arabic_consistency"] == pytest.approx(0.4)
    assert rewards_dec["numeric_format"] == pytest.approx(0.4)
    assert rewards_dec["correctness"] == pytest.approx(2.0)

    completion_frac = (
        "<think>لدينا ثلاثة أجزاء من أصل أربعة أجزاء متساوية في الشكل الهندسي المعطى "
        "لذلك نمثل النسبة ككسر بسيط.</think>\n"
        "<answer>٣/٤</answer>"
    )
    rewards_frac = compute_all_rewards(completion_frac, "0.75")
    assert rewards_frac["numeric_format"] == pytest.approx(0.4)
    assert rewards_frac["correctness"] == pytest.approx(2.0)


def test_duplicate_think_tags_strictly_penalized() -> None:
    completion = (
        "<think><think>نحسب الناتج خطوة بخطوة حتى نصل إلى الحل الصحيح.</think>"
        "<answer>10</answer>"
    )
    think_text, answer_text, is_strict = extract_tags(completion)
    assert think_text is None
    assert answer_text is None
    assert is_strict is False
    assert format_reward([completion]) == [0.0]


def test_minor_trailing_text_gets_partial_format_reward() -> None:
    completion = (
        "<think>نحسب الناتج خطوة بخطوة حتى نصل إلى الحل الصحيح.</think>"
        "<answer>10</answer> شكراً"
    )
    assert format_reward([completion]) == [0.1]


def test_english_code_switching_reduces_arabic_consistency() -> None:
    completion = (
        "<think>نحسب القيمة المطلوبة أولاً ثم we calculate the final sum here بوضوح.</think>"
        "<answer>42</answer>"
    )
    score = arabic_consistency_reward([completion])[0]
    assert 0.0 < score < 0.4


def test_cjk_code_switching_reduces_arabic_consistency() -> None:
    completion = (
        "<think>نحسب مجموع الأعداد المعطاة في المسألة ثم نتحقق من النتيجة 因此答案是 واضحة.</think>"
        "<answer>42</answer>"
    )
    score = arabic_consistency_reward([completion])[0]
    assert 0.0 < score < 0.4


def test_heavy_math_equations_not_penalized_by_arabic_consistency() -> None:
    completion = (
        "<think>نحسب الخطوات الحسابية بدقة كاملة: "
        "15 + 25 = 40، ثم 40 * 2 = 80، ثم 80 / 4 = 20 - 5 = 15 (100%).</think>"
        "<answer>15</answer>"
    )
    score = arabic_consistency_reward([completion])[0]
    assert score == pytest.approx(0.4)


def test_short_gaming_string_gets_reduced_arabic_score() -> None:
    completion = "<think>نعم</think><answer>5</answer>"
    score = arabic_consistency_reward([completion])[0]
    # 3 Arabic letters / 20 required = 0.15 * 0.4 = 0.06
    assert score == pytest.approx(0.06)


def test_degenerate_repetition_loop_triggers_negative_penalty() -> None:
    repeated_phrase = "نفس الجملة تتكرر دائما " * 15
    completion = f"<think>{repeated_phrase.strip()}</think><answer>7</answer>"
    penalty = repetition_penalty_reward([completion])[0]
    assert -0.5 <= penalty < 0.0


def test_normal_reasoning_has_zero_repetition_penalty() -> None:
    completion = (
        "<think>اشترى خالد خمسة أقلام بسعر ريالين لكل قلم، ثم اشترى ثلاثة دفاتر "
        "بسعر أربعة ريالات للدفتر الواحد، فيكون المجموع الكلي اثنان وعشرون ريالاً.</think>"
        "<answer>22</answer>"
    )
    assert repetition_penalty_reward([completion]) == [0.0]


def test_trl_chat_message_completions_supported() -> None:
    chat_completions = [
        [
            {
                "role": "assistant",
                "content": (
                    "<think>نجمع العددين عشرة وعشرين للحصول على الناتج الصحيح المطلوب.</think>"
                    "<answer>30</answer>"
                ),
            }
        ]
    ]
    assert format_reward(chat_completions) == [0.5]
    assert numeric_format_reward(chat_completions) == [0.4]
    assert correctness_reward(chat_completions, ["30"]) == [2.0]
    assert arabic_consistency_reward(chat_completions)[0] == pytest.approx(0.4)
    assert repetition_penalty_reward(chat_completions) == [0.0]


def test_answer_only_without_think_scores_numeric_and_correctness_only() -> None:
    completion = "الإجابة النهائية هي <answer>42</answer>"
    rewards = compute_all_rewards(completion, "42")
    assert rewards["format"] == pytest.approx(0.0)
    assert rewards["arabic_consistency"] == pytest.approx(0.0)
    assert rewards["numeric_format"] == pytest.approx(0.4)
    assert rewards["correctness"] == pytest.approx(2.0)
    assert rewards["repetition_penalty"] == pytest.approx(0.0)


def test_arabic_gated_correctness_and_unit_consistency_weight() -> None:
    from src.rewards import build_reward_funcs

    arabic_comp = (
        "<think>نجمع العددين عشرة وعشرين خطوة بخطوة لنحصل على الناتج الصحيح.</think>"
        "<answer>30</answer>"
    )
    english_comp = (
        "<think>First we add ten and twenty step by step to get the final answer.</think>"
        "<answer>30</answer>"
    )
    wrong_comp = (
        "<think>نجمع العددين عشرة وعشرين خطوة بخطوة لنحصل على الناتج.</think>"
        "<answer>99</answer>"
    )

    funcs = build_reward_funcs(
        arabic_gated_correctness=True,
        arabic_consistency_weight=1.0,
    )
    assert [f.__name__ for f in funcs] == [
        "format_reward",
        "arabic_consistency_reward",
        "numeric_format_reward",
        "correctness_reward",
        "repetition_penalty_reward",
    ]
    ara_fn = funcs[1]
    corr_fn = funcs[3]

    assert ara_fn([arabic_comp])[0] == pytest.approx(1.0)
    assert ara_fn([english_comp])[0] == pytest.approx(0.0)
    assert corr_fn([arabic_comp, english_comp, wrong_comp], ["30", "30", "30"]) == pytest.approx(
        [2.0, 0.8, 0.0]
    )
