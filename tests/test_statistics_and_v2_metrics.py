"""Unit and adversarial tests for Evaluation Framework v2, stats, and 3-way split."""

from __future__ import annotations

import pytest

from src.data_loader import split_train_dev, verify_three_way_disjointness
from src.evaluation.statistics import (
    mcnemar_test,
    paired_bootstrap_ci,
    spearman_length_accuracy,
)
from src.rewards import (
    arabic_letter_ratio,
    count_cjk_chars,
    count_reasoning_stats,
    find_english_prose_words,
    is_joint_arabic_correct,
    is_truncated,
)


def test_paired_bootstrap_ci_positive_delta() -> None:
    y_a = [0, 0, 1, 0, 1, 0, 0, 1, 0, 0]
    y_b = [1, 1, 1, 0, 1, 1, 0, 1, 1, 0]
    res = paired_bootstrap_ci(y_a, y_b, n_bootstrap=500, seed=42)
    assert res["delta"] == pytest.approx(0.4)
    assert res["ci_low"] <= res["delta"] <= res["ci_high"]
    assert res["ci_low"] > 0.0


def test_mcnemar_test_discordant_counts() -> None:
    y_a = [1, 1, 0, 0, 1, 0]
    y_b = [1, 0, 1, 1, 0, 1]
    res = mcnemar_test(y_a, y_b)
    assert res["b"] == 2
    assert res["c"] == 3
    assert 0.0 < res["p_value"] <= 1.0


def test_mcnemar_test_identical() -> None:
    y = [1, 0, 1, 0]
    res = mcnemar_test(y, y)
    assert res["b"] == 0
    assert res["c"] == 0
    assert res["p_value"] == 1.0


def test_spearman_length_accuracy_monotonic() -> None:
    lengths = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    correct = [0, 0, 0, 1, 1, 1]
    res = spearman_length_accuracy(lengths, correct)
    assert res["rho"] > 0.8
    assert res["p_value"] < 0.05


def test_is_joint_arabic_correct_adversarial() -> None:
    # Correct answer but English reasoning -> must be False
    eng_comp = "<think>Let us solve this step by step: 2 + 2 = 4.</think><answer>4</answer>"
    assert is_joint_arabic_correct(eng_comp, "4", min_arabic_purity=0.90) is False

    # Correct answer and pure Arabic reasoning -> must be True
    ara_comp = "<think>نجمع العددين اثنين واثنين فنحصل على أربعة.</think><answer>4</answer>"
    assert is_joint_arabic_correct(ara_comp, "4", min_arabic_purity=0.90) is True

    # Wrong answer and pure Arabic reasoning -> must be False
    wrong_comp = "<think>نجمع العددين اثنين واثنين فنحصل على خمسة.</think><answer>5</answer>"
    assert is_joint_arabic_correct(wrong_comp, "4", min_arabic_purity=0.90) is False


def test_math_variable_exemption() -> None:
    text = "لنفرض x = 5 إذن 2x = 10"
    assert find_english_prose_words(text) == []
    assert arabic_letter_ratio(text) == pytest.approx(1.0)
    assert count_cjk_chars(text) == 0


def test_english_prose_and_cjk_still_flagged() -> None:
    text = "لنفرض therefore x = 5 你好"
    assert find_english_prose_words(text) == ["therefore"]
    assert count_cjk_chars(text) == 2
    assert arabic_letter_ratio(text) < 0.90


def test_is_truncated_and_reasoning_stats() -> None:
    assert is_truncated("<think>خطوة أولى بدون إغلاق") is True
    assert is_truncated("<think>خطوة</think><answer>4") is True
    assert is_truncated("<think>خطوة</think><answer>4</answer>") is False

    stats = count_reasoning_stats("الخطوة الأولى.\nالخطوة الثانية.")
    assert stats["chars"] > 0
    assert stats["words"] == 4
    assert stats["steps"] == 2


def test_three_way_split_disjointness() -> None:
    train_rows = [
        {"problem_id": f"id_train_{i}", "question": f"سؤال تدريب {i}", "ground_truth": str(i)}
        for i in range(20)
    ]
    test_rows = [
        {"problem_id": f"id_test_{i}", "question": f"سؤال اختبار {i}", "ground_truth": str(i)}
        for i in range(5)
    ]
    train_v2, dev = split_train_dev(train_rows, test_rows=test_rows, dev_size=5, seed=42)
    assert len(train_v2) == 15
    assert len(dev) == 5
    verify_three_way_disjointness(train_v2, dev, test_rows)

    # Inject duplicate normalized text and confirm ValueError
    bad_dev = [{"problem_id": "id_dup", "question": "سؤال   اختبار 0", "ground_truth": "0"}]
    with pytest.raises(ValueError, match="overlap"):
        verify_three_way_disjointness(train_v2, bad_dev, test_rows)
