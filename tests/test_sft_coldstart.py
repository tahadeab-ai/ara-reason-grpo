"""Unit tests for src/sft_coldstart.py."""

from __future__ import annotations

import json
from pathlib import Path

from src.rewards import extract_tags
from src.sft_coldstart import (
    build_sft_examples,
    extract_sft_steps,
    format_sft_target,
    load_manifest_test_ids,
)


def test_extract_sft_steps_and_format_target() -> None:
    raw = "نضرب 3 في 4 لنحصل على 12 ريالاً.\n#### 12"
    steps = extract_sft_steps(raw)
    assert steps == "نضرب 3 في 4 لنحصل على 12 ريالاً."
    target = format_sft_target(steps, "12")
    assert target == "<think>\nنضرب 3 في 4 لنحصل على 12 ريالاً.\n</think>\n<answer>12</answer>"
    think_text, ans_text, is_strict = extract_tags(target)
    assert is_strict is True
    assert think_text == steps
    assert ans_text == "12"


def test_build_sft_examples_filters_english_and_disjoint_test_ids(tmp_path: Path) -> None:
    manifest = tmp_path / "eval_manifest.json"
    manifest.write_text(json.dumps({"problem_ids": ["test_id_1"]}), encoding="utf-8")
    forbidden = load_manifest_test_ids(manifest)
    assert forbidden == {"test_id_1"}

    rows = [
        {
            "problem_id": "test_id_1",
            "question": "سؤال اختبار",
            "ground_truth": "5",
            "raw_answer": "نجمع العددين اثنين وثلاثة لنحصل على خمسة.\n#### 5",
        },
        {
            "problem_id": "eng_id",
            "question": "سؤال إنجليزي",
            "ground_truth": "10",
            "raw_answer": "We multiply 2 by 5 to get ten.\n#### 10",
        },
        {
            "problem_id": "clean_ar_1",
            "question": "اشترى أحمد 3 دفاتر بسعر 4 ريالات. كم دفع؟",
            "ground_truth": "12",
            "raw_answer": "نضرب عدد الدفاتر في سعر الدفتر الواحد: 3 × 4 = 12.\n#### 12",
        },
    ]
    selected = build_sft_examples(
        train_rows=rows,
        forbidden_test_ids=forbidden,
        num_examples=400,
        min_arabic_ratio=0.60,
        seed=42,
    )
    assert len(selected) == 1
    assert selected[0]["problem_id"] == "clean_ar_1"
    assert selected[0]["target"].startswith("<think>\n")
    assert selected[0]["target"].endswith("</think>\n<answer>12</answer>")
